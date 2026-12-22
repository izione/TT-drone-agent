"""Train the drone policy (drone_policy.BeliefPolicy) and compare it with the fixed policies.

    python scripts/train_drone_policy.py --dpf runs/drone/best.pt --out runs/policy --steps 1000
    python scripts/train_drone_policy.py --detector --eval-only      # fixed policies only, no images

Loss: NLL of the robot's true position under the belief (nll_loss) + --w-view x share of time the robot is outside
the view, differentiated through the drone's dynamics and the filter weights. The filter stays fixed.
The policy gets the belief and the drone's current image (--no-image: the belief only, for comparison), so that it can
search along roads and edges of obstacles when it has lost the robot.
First the encoder of the belief is trained alone for --pre-steps steps (BeliefSummary.loss: its 8 vectors have to describe the
particles), on beliefs of the filter with the simulated detector, without images. Then the whole policy:
a share --p-lost of the training steps starts when the robot is out of sight: the robot drives under an obstacle, the
current policy flies on for --warm steps without gradient, and only then the training episode begins (lost_paths).
"found again": of the times the robot leaves an obstacle outside the view, share in which it is seen within 10 s.
Selection uses the validation episodes, the final table separate test episodes.
"""
from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agv_occsim.drone_env import DroneEnv, DroneEnvConfig, load_branch  # noqa: E402
from agv_occsim.drone_pf import load_drone_pf  # noqa: E402
from agv_occsim.drone_policy import (BeliefPolicy, ClosedLoop, DPFLoop, cover_mass, entropy_gain, follow_mean,  # noqa: E402
                                     lost_paths, nll_loss, robot_paths, sample_beliefs, state_metrics, view_loss)


@torch.no_grad()
def evaluate(loop, policy, paths, seed=0):
    if isinstance(policy, BeliefPolicy):
        policy.eval()
    r = loop.run(policy, paths, torch.Generator(device=loop.dev).manual_seed(seed))
    return state_metrics(r, paths)


def show(name, m):
    print(f"{name:17s} NLL {m['nll']:.2f} (se {m['nll_se']:.2f}, visible {m['nll_vis']:.2f}, not visible {m['nll_hid']:.2f})  position error {m['err']:.2f} m (se {m['se']:.2f}, median {m['p50']:.2f}, 95 % {m['p95']:.2f})  "
          f"< 0.5 m: {100 * m['stable']:.0f} %  velocity error {m['err_v']:.2f} m/s  "
          f"in view {100 * m['in_view']:.0f} %  visible {100 * m['visible']:.0f} %  found again {100 * m['again']:.0f} %", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dpf", help="checkpoint of train_drone_pf.py: belief of the differentiable PF on images")
    src.add_argument("--detector", action="store_true", help="belief of the filter with the simulated detector")
    ap.add_argument("--out", default="runs/policy")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=4, help="the batch runs in this many parts, gradients are added up: less memory, same gradient size")
    ap.add_argument("--T", type=int, default=300, help="steps of 0.1 s per training episode")
    ap.add_argument("--pre-steps", type=int, default=2000, help="training of the belief encoder alone, 0: none")
    ap.add_argument("--p-lost", type=float, default=0.5, help="share of training steps that start with the robot out of sight")
    ap.add_argument("--warm", type=int, nargs=2, default=[100, 300],
                    help="steps before such an episode, drawn from this range; the robot is hidden 50 steps after their start")
    ap.add_argument("--N", type=int, default=None, help="particles (default: as the DPF was trained; detector: 300)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w-view", type=float, default=10.0, help="weight of the helper loss (0: NLL only)")
    ap.add_argument("--action", choices=["position", "velocity"], default="position",
                    help="output of the policy: target relative to the drone, or velocity command (comparison)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--no-image", action="store_true", help="the policy does not see the image")
    ap.add_argument("--memory-steps", type=int, default=512, help="how far back the policy remembers while the robot is out of sight; one entry per 10 steps")
    ap.add_argument("--res", type=int, default=64, help="image size with --detector (--dpf: that of the checkpoint)")
    ap.add_argument("--eval-episodes", type=int, default=64)
    ap.add_argument("--eval-T", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--branch", default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.batch % a.accum:
        ap.error("--batch must be a multiple of --accum")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    cfg = dict(res=a.res, branch=load_branch(a.branch) if a.branch else None)
    if a.dpf:
        pf, cfg["res"] = load_drone_pf(a.dpf, a.device, **({"n_particles": a.N} if a.N else {}))
    env = DroneEnv(DroneEnvConfig(**cfg))
    loop = DPFLoop(env, pf) if a.dpf else ClosedLoop(env, a.N or 300, device=a.device)
    paths = lambda k, B, T: robot_paths(env, np.random.default_rng([a.seed, k]), B, T)
    test = paths(2, a.eval_episodes, a.eval_T)
    if not a.eval_only:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        val, rng = paths(1, a.eval_episodes, a.eval_T), np.random.default_rng([a.seed, 0])
        pol = BeliefPolicy(a.action, a.hidden, env.cfg.v_max, image=not a.no_image, slots=max(-(-a.memory_steps // 10), 1)).to(a.device)
        opt = torch.optim.Adam(pol.parameters(), a.lr)
        gen, best, t0 = torch.Generator(device=a.device).manual_seed(a.seed), np.inf, time.time()
        if a.pre_steps:
            pretrain(pol, env, rng, a, pf.n if a.dpf else a.N or 300)
        for step in range(a.steps + 1):
            if step % a.eval_every == 0 or step == a.steps:
                m = evaluate(loop, pol, val)
                show(f"val {step}", m)
                if m["nll"] < best:
                    best = m["nll"]
                    torch.save(dict(args=pol.args, state=pol.state_dict(), step=step), out / "best.pt")
            if step == a.steps:
                break
            pol.train()
            warm = int(rng.integers(a.warm[0], a.warm[1] + 1)) if rng.random() < a.p_lost else 0
            opt.zero_grad()
            loss, start = 0.0, []
            for _ in range(a.accum):
                B = a.batch // a.accum
                r = loop.run(pol, lost_paths(env, rng, B, warm + a.T) if warm else robot_paths(env, rng, B, a.T), gen, warm)
                part = (nll_loss(r) + a.w_view * view_loss(r["margin"])) / a.accum
                part.backward()
                loss += float(part)
                start.append(float(r["visible"][:, 0].float().mean()))
                del r, part                                       # frees the graph before the next part
            gn = float(nn_clip(pol.parameters()))
            if np.isfinite(gn):
                opt.step()
            if step % 10 == 0:
                lost = f"after {warm} steps, visible at the start {100 * np.mean(start):.0f} % " if warm else ""
                peak = f", GPU peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if torch.cuda.is_available() else ""
                print(f"step {step}: loss {loss:.3f} grad {gn:.3f} {lost}({time.time() - t0:.0f} s{peak})", flush=True)
        pol.load_state_dict(torch.load(out / "best.pt")["state"])
    policies = dict(follow_mean=follow_mean, cover_mass=cover_mass, entropy_gain=entropy_gain,
                    entropy_gain_miss=partial(entropy_gain, count_miss=True))
    for name, p in {**policies, **({} if a.eval_only else {"learned": pol})}.items():
        show(name, evaluate(loop, p, test))


def pretrain(pol, env, rng, a, n: int, batch: int = 64, fresh: int = 100):
    """Belief encoder alone; new beliefs every ``fresh`` steps. Prints the loss on beliefs that were not trained on."""
    net, g = pol.summary, torch.Generator().manual_seed(a.seed)
    opt, get = torch.optim.Adam(net.parameters(), 1e-3), lambda B: [x.to(a.device) for x in sample_beliefs(env, rng, g, B, n=n)]
    val = get(8)
    for step in range(a.pre_steps + 1):
        if step % fresh == 0:
            if step % 500 == 0 or step == a.pre_steps:
                with torch.no_grad():
                    print(f"belief encoder {step}: {float(net.loss(*val)):.3f}", flush=True)
            data = get(16)
        i = torch.randint(len(data[0]), (batch,), device=a.device)
        rel, vel, w = (x[i] for x in data)
        flip = torch.randint(0, 2, (batch, 1, 2), device=a.device) * 2.0 - 1      # mirrored worlds, as in the training of the policy
        rel, vel = rel * flip, vel * flip
        if step % 2:
            rel, vel = rel.flip(-1), vel.flip(-1)
        opt.zero_grad()
        net.loss(rel, vel, w).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()


def nn_clip(params):
    return torch.nn.utils.clip_grad_norm_(params, 1.0)


if __name__ == "__main__":
    main()
