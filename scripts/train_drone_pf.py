"""Training on the drone's partial views in three stages (GPU).

    python scripts/train_drone_pf.py --out runs/drone
    python scripts/train_drone_pf.py --out runs/drone_smoke --pre-steps 2 --trans-steps 4 --steps 2 --batch 1 \\
        --frames 4 --seq-len 8 --N 32 --val-seqs 2 --width 8 --workers 0                # smoke test

1 pre    observation network alone: single-frame loss on independent frames (drone_pf.random_frames)
2 trans  transition alone (transition.VelocityTransition); the observation model is frozen, so it cannot make up
         for a wrong transition or the other way round. Posterior NLL of the true position over sequences of --seq-len frames.
         The time the robot is unseen grows (--hide-limits, seconds, 0 = no limit) while the kernel of the NLL
         shrinks from --kde-start m to its final width (drone_pf.curriculum).
3 joint  observation network, temperature and transition together, all steps, final kernel:
         posterior NLL (hidden steps x --hid-weight) + --aux x single-frame loss
         With --propose particles per step from the score map (drone_pf, "proposer") and their learned prior probability.
         They are switched off in stage 2: they would repair the belief at every reappearance and hide the errors of
         the transition. "joint 0" in the log is stage 2 plus the untrained proposer.
--pre-steps, --trans-steps, --steps: length of the stages, 0 skips one.

There is one map, for training and validation; validation uses other episodes of it, always all steps, the final
kernel and systematic resampling. nll_0_2s ... nll_10s: NLL by the time the robot has been unseen. Step 0 of stage 2 is
the trained observation network with the hand-set transition: stage 2 has to beat it.
The filter gets images and the drone position; it knows neither the robot's odometry and dynamics nor the
map. The drone is flown by DroneEnv.escort when the images are recorded. --transition fixed: hand-set transition, no stage 2.
Writes to --out: pre.pt (stage 1), trans.pt (best of stage 2), best.pt, last.pt, log.csv; best.pt is the input of
train_drone_policy.py --dpf. --init pre.pt skips stage 1, --init trans.pt stages 1 and 2.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agv_occsim.drone_env import DroneEnv, DroneEnvConfig, load_branch  # noqa: E402
from agv_occsim.drone_pf import (DronePF, curriculum, dpf_loss, make_sequence, obs_loss_drone, random_frames,  # noqa: E402
                                 save_drone_pf, unseen_steps, until_lost)
from agv_occsim.obs_model import ObsNet  # noqa: E402
from agv_occsim.resampling import RESAMPLERS  # noqa: E402

KEYS = ("images", "geom", "pose", "hidden")
UNSEEN = ((0, 2), (2, 5), (5, 10), (10, math.inf))        # s, bins of the validation NLL


def make_env(a):
    return DroneEnv(DroneEnvConfig(res=a.res, branch=load_branch(a.branch) if a.branch else None))


class Stream(IterableDataset):
    def __init__(self, a, frames: bool):
        self.a, self.frames = a, frames

    def __iter__(self):
        wi, a = get_worker_info(), self.a
        rng, env = np.random.default_rng([a.seed, wi.id if wi else 0, int(self.frames)]), make_env(a)
        while True:
            if self.frames:
                yield {k: torch.from_numpy(v) for k, v in random_frames(env, rng, a.frames).items()}
            else:
                yield collate([make_sequence(env, rng, a.seq_len, a.p_hid) for _ in range(a.batch)])


def collate(s):
    return {k: torch.from_numpy(np.stack([x[k] for x in s])) for k in KEYS}


def to_device(b, dev):
    b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    b["images"] = b["images"].movedim(-1, -3).float() / 255.0
    return b


@torch.no_grad()
def evaluate(pf, val, dev, amp):
    keep = pf.resample
    pf.set_resampler("systematic")
    gen, acc = torch.Generator(device=dev).manual_seed(0), []
    for b in val:
        b = to_device(b, dev)
        with torch.autocast(dev.type, enabled=amp):
            F, o = pf.scores(b["images"])
        r = pf(None, b["geom"], b["pose"], gen, F=F, outside=o)
        fr = pf.frame_loss(F, o, b["geom"], b["pose"])
        acc.append([x.cpu().flatten() for x in (r["rho"], r["nll"], r["err"], b["hidden"], fr, unseen_steps(b["hidden"]) * pf.dt)])
    pf.resample = keep
    rho, nll, err, hid, fr, sec = (torch.cat(x) for x in zip(*acc))
    m = lambda x, s: float(x[s].mean()) if s.any() else math.nan
    return dict(nll=float(nll.mean()), nll_vis=m(nll, ~hid), nll_hid=m(nll, hid),
                **{f"nll_{a}_{b}s" if b < math.inf else f"nll_{a}s": m(nll, (sec > a + 1e-3) & (sec <= b + 1e-3)) for a, b in UNSEEN},
                err_vis=m(err, ~hid),
                err_hid=m(err, hid), frame=float(fr.mean()), temp=float(pf.temp),
                eps=float(torch.sigmoid(pf.logit_eps)) if pf.propose else 0.0, proposed=float((rho > 0.01).float().mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=None, help="pre.pt of an earlier run: skip stage 1; trans.pt, best.pt, last.pt: skip stages 1 and 2")
    ap.add_argument("--pre-steps", type=int, default=20000)
    ap.add_argument("--pre-lr", type=float, default=3e-4)
    ap.add_argument("--frames", type=int, default=32, help="frames per stage-1 step")
    ap.add_argument("--trans-steps", type=int, default=3000, help="stage 2")
    ap.add_argument("--hide-limits", type=float, nargs="+", default=[2, 5, 10, 0],
                    help="stage 2, equal parts: longest time unseen that counts, in s; 0: no limit")
    ap.add_argument("--kde-start", type=float, default=1.0, help="stage 2: kernel sd of the NLL in the first part, m")
    ap.add_argument("--steps", type=int, default=5000, help="stage 3")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-trans", type=float, default=1e-3, help="stage 2; a tenth of it in stage 3 after stage 2")
    ap.add_argument("--batch", type=int, default=2, help="sequences per step of stages 2 and 3")
    ap.add_argument("--seq-len", type=int, default=300, help="frames per sequence (10 Hz); an obstacle hides the robot for about 18 s")
    ap.add_argument("--N", type=int, default=256, help="particles")
    ap.add_argument("--propose", type=int, default=32, help="stage 3: particles per step drawn from the score map, 0: none")
    ap.add_argument("--resample", choices=sorted(RESAMPLERS), default="systematic")
    ap.add_argument("--transition", choices=["learned", "fixed"], default="learned")
    ap.add_argument("--branch", default=None, help="branch probabilities saved by drone_simulator.html (json)")
    ap.add_argument("--hid-weight", type=float, default=2.0)
    ap.add_argument("--aux", type=float, default=0.1)
    ap.add_argument("--p-hid", type=float, default=0.8, help="share of sequences in which the robot drives under an obstacle and out again")
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--net-chunk", type=int, default=50, help="stage 3: images per network call, recomputed in the backward pass; fits 8 GB. 0: store everything (about 8 GB more at --batch 2, a little faster)")
    ap.add_argument("--val-seqs", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--workers", type=int, default=min(4, (os.cpu_count() or 2) - 1))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs" / "drone"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    env, net_args = make_env(a), dict(width=a.width, depth=3)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        net_args = ck["net_args"]
    whole = bool(a.init) and "n_particles" in ck                   # a filter, not only the network
    net = ObsNet(**net_args)
    if a.init and not whole:
        net.load_state_dict(ck["state_dict"])
    net = net.to(dev)
    loader = lambda frames: DataLoader(Stream(a, frames), batch_size=None, num_workers=a.workers,
                                       pin_memory=dev.type == "cuda")

    def update(loss, opt, params):
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        scaler.step(opt)
        scaler.update()

    if not a.init and a.pre_steps:
        opt, t0, run = torch.optim.AdamW(net.parameters(), a.pre_lr, weight_decay=1e-4), time.time(), []
        for step, b in enumerate(loader(True), 1):
            b = to_device(b, dev)
            with torch.autocast(dev.type, enabled=amp):
                F, o = net(b["images"])
            loss = obs_loss_drone(F.float(), o.float(), b["geom"], b["pose"], env.cfg.fov).mean()
            update(loss, opt, list(net.parameters()))
            run.append(loss.item())
            if step % a.eval_every == 0 or step == a.pre_steps:
                print(f"pre {step}: loss {np.mean(run):.3f} ({time.time() - t0:.0f}s)", flush=True)
                run = []
            if step >= a.pre_steps:
                break
        torch.save(dict(state_dict=net.state_dict(), net_args=net_args, args=vars(a)), out / "pre.pt")

    pf = DronePF(net, env.cfg.fov, n_particles=a.N, resample=a.resample, dt=env.dt).to(dev)
    if whole:
        pf.load_state_dict(ck["state_dict"])
    learned = a.transition == "learned"
    pf.propose = 0
    vrng = np.random.default_rng([a.seed, 99])
    val = [collate([make_sequence(env, vrng, a.seq_len, a.p_hid)]) for _ in range(a.val_seqs)]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    fh, t0, best = open(out / "log.csv", "w", newline=""), time.time(), math.inf
    log = csv.writer(fh)

    def check(stage, step, run, name):
        """Validation; writes last.pt and, if it is the best so far, ``name``. Returns the NLL."""
        nonlocal best
        m = evaluate(pf, val, dev, amp)
        if not fh.tell():
            log.writerow(["stage", "step", "train_loss", *m, "sec"])
        tr = float(np.mean(run)) if run else math.nan
        log.writerow([stage, step, tr, *m.values(), round(time.time() - t0)])
        fh.flush()
        print(f"{stage} {step}: train {tr:.3f} " + " ".join(f"{k}={v:.3f}" for k, v in m.items())
              + (f" gpu_peak={torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB" if dev.type == "cuda" else "") + f" ({time.time() - t0:.0f}s)", flush=True)
        save = lambda n: save_drone_pf(out / n, pf, net_args, a.res, args=vars(a), stage=stage, step=step, metrics=m)
        save("last.pt")
        if m["nll"] < best:
            best = m["nll"]
            save(name)
        return m["nll"]

    if learned and a.trans_steps and not whole:
        pf.requires_grad_(False)
        pf.trans.requires_grad_(True)
        opt, run = torch.optim.AdamW(pf.trans.parameters(), a.lr_trans, weight_decay=1e-4), []
        first, was = check("trans", 0, run, "trans.pt"), None
        for step, b in enumerate(loader(False), 1):
            sec, sd = curriculum(step, a.trans_steps, a.hide_limits, a.kde_start, pf.kde_sd)
            if (sec, sd) != was:
                was = sec, sd
                print(f"trans {step}: unseen up to {sec or 'any number of'} s, kernel {sd:.2f} m", flush=True)
            use = until_lost(b["hidden"], round(sec / env.dt))
            T = max(int(use.sum(1).max()), 2)                      # later frames count in no sequence
            b, use = to_device({k: v[:, :T] for k, v in b.items()}, dev), use[:, :T].to(dev)
            with torch.no_grad(), torch.autocast(dev.type, enabled=amp):
                F, o = pf.scores(b["images"])
            r = pf(None, b["geom"], b["pose"], gen, F=F, outside=o, kde_sd=sd)
            loss = dpf_loss(r, b["hidden"], a.hid_weight, use=use)
            update(loss, opt, list(pf.trans.parameters()))
            run.append(loss.item())
            if step % a.eval_every == 0 or step == a.trans_steps:
                check("trans", step, run, "trans.pt")
                run = []
            if step >= a.trans_steps:
                break
        ck = torch.load(out / "trans.pt", map_location=dev, weights_only=False)
        pf.load_state_dict(ck["state_dict"])                       # best of the stage
        print(f"stage 2: validation NLL {first:.3f} with the hand-set transition, {best:.3f} at best (step {ck['step']})"
              + ("" if best < first else ": NO GAIN, do not train a policy on this filter"), flush=True)
        shutil.copy(out / "trans.pt", out / "best.pt")

    pf.requires_grad_(True)
    pf.propose = a.propose
    pf.logit_eps.requires_grad_(a.propose > 0)
    pf.trans.requires_grad_(learned)
    groups = [dict(params=[*net.parameters(), pf.log_temp], lr=a.lr)]
    if learned:
        groups.append(dict(params=list(pf.trans.parameters()), lr=a.lr_trans * (0.1 if a.trans_steps or whole else 1.0)))
    if a.propose:
        groups.append(dict(params=[pf.logit_eps], lr=a.lr_trans, weight_decay=0.0))
    opt, run = torch.optim.AdamW(groups, weight_decay=1e-4), []
    check("joint", 0, run, "best.pt")
    if not (out / "best.pt").exists():
        shutil.copy(out / "last.pt", out / "best.pt")
    for step, b in enumerate(loader(False) if a.steps else (), 1):
        b = to_device(b, dev)
        with torch.autocast(dev.type, enabled=amp):
            F, o = pf.scores(b["images"], a.net_chunk)
        r = pf(None, b["geom"], b["pose"], gen, F=F, outside=o)
        loss = dpf_loss(r, b["hidden"], a.hid_weight, pf.frame_loss(F, o, b["geom"], b["pose"]), a.aux)
        update(loss, opt, [p for p in pf.parameters() if p.requires_grad])
        run.append(loss.item())
        if step % a.eval_every == 0 or step == a.steps:
            check("joint", step, run, "best.pt")
            run = []
        if step >= a.steps:
            break
    fh.close()


if __name__ == "__main__":
    main()
