import tempfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agv_occsim.drone_env import OBSTACLES, DroneEnv, DroneEnvConfig  # noqa: E402
from agv_occsim.drone_pf import (P_OUT, DronePF, curriculum, dpf_loss, load_drone_pf, make_sequence, obs_loss_drone,  # noqa: E402
                                 random_frames, save_drone_pf, unseen_steps, until_lost, view_geom, world_to_px)
from agv_occsim.transition import VelocityTransition  # noqa: E402
from agv_occsim.obs_model import ObsNet  # noqa: E402


def oracle_scores(s, res, sd=0.1, low=-12.0):
    """What a perfect single-frame model would output: a peak when the robot is seen; else
    low on the visible ground and 0 under obstacles / outside the view."""
    T, g = len(s["pose"]), s["geom"]
    c = np.arange(res) + 0.5
    X, Y = g[:, 0, None, None] + c[None, None] / g[:, 2, None, None], g[:, 1, None, None] - c[None, :, None] / g[:, 3, None, None]
    X, Y = np.broadcast_arrays(X, Y)
    under = np.any([(X > a) & (X < c_) & (Y > b) & (Y < d) for a, b, c_, d in OBSTACLES], 0)
    d2 = (X - s["pose"][:, 0, None, None]) ** 2 + (Y - s["pose"][:, 1, None, None]) ** 2
    hid = s["hidden"][:, None, None]
    F = np.where(hid, np.where(under, 0.0, low), np.maximum(-0.5 * d2 / sd ** 2, low))
    out = np.where(s["hidden"], 0.0, low)
    return torch.tensor(F, dtype=torch.float32)[None], torch.tensor(out, dtype=torch.float32)[None]


def batch(s):
    return [torch.from_numpy(s[k])[None] for k in ("geom", "pose")]


def test_geometry_matches_the_rendered_robot():
    env = DroneEnv(DroneEnvConfig(res=64))
    f = random_frames(env, np.random.default_rng(0), 40)
    u, v = world_to_px(torch.from_numpy(f["geom"]), torch.from_numpy(f["pose"][:, :1]), torch.from_numpy(f["pose"][:, 1:2]))
    n = 0
    for i in range(40):
        q = f["geom"][i, :2] + (3.0, -3.0)
        if env.visibility(f["pose"][i], q)[2] == 1:
            assert f["images"][i, int(v[i]), int(u[i])].max() < 40
            n += 1
        elif env.visibility(f["pose"][i], q)[2] == 0:
            assert (f["images"][i].max(-1) > 40).all()
    assert n > 10


def test_single_frame_loss_is_a_normalised_nll():
    """Summed over all cells and the outside event, exp(-loss) is 1."""
    g = torch.Generator().manual_seed(0)
    F, o, fov = torch.randn(1, 6, 6, generator=g), torch.randn(1, generator=g), 6.0
    geom = torch.from_numpy(view_geom(np.zeros((1, 2)), fov, 6))
    xs = torch.arange(6) - 2.5
    P = torch.cartesian_prod(xs, xs)
    M = len(P)
    li = obs_loss_drone(F.expand(M, -1, -1), o.expand(M), geom.expand(M, -1), P, fov)
    lo = obs_loss_drone(F, o, geom, torch.tensor([[5.0, 0.0]]), fov)
    assert abs(float((-li).exp().sum() + (-lo).exp()) - 1) < 1e-4 and 0 < P_OUT < 1


def test_pf_tracks_hidden_robot_with_oracle_scores():
    env, rng = DroneEnv(DroneEnvConfig(res=48)), np.random.default_rng(1)
    pf, errs = DronePF(ObsNet(8, 2), n_particles=512, resample="systematic", transition=VelocityTransition()), []
    for i in range(4):
        s = make_sequence(env, rng, 300, 1.0, render=False)
        F, o = oracle_scores(s, 48)
        with torch.no_grad():
            r = pf(None, *batch(s), torch.Generator().manual_seed(i), F=F, outside=o)
        assert torch.isfinite(r["nll"]).all()
        e, first = r["err"][0].numpy(), int(np.argmax(s["hidden"]))
        assert s["hidden"].any() and (first < 10 or e[:first].mean() < 0.15)    # before the robot is first hidden
        errs.append(e[first:first + 30])
    assert np.median(np.concatenate(errs)) < 1.5                      # the first 3 s without seeing it


def test_checkpoint_restores_the_whole_filter():
    args = dict(width=8, depth=2)
    pf = DronePF(ObsNet(**args), n_particles=32, temp=0.7)
    torch.nn.init.normal_(pf.trans.net[-1].weight, 0, 0.1)
    s = make_sequence(DroneEnv(DroneEnvConfig(res=32)), np.random.default_rng(0), 6, 0.0)
    run = lambda f: f(torch.from_numpy(s["images"])[None].movedim(-1, -3).float() / 255, *batch(s), torch.Generator().manual_seed(0))["nll"]
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        save_drone_pf(Path(d) / "a.pt", pf, args, 32, step=3)
        pf2, res = load_drone_pf(Path(d) / "a.pt")
        assert res == 32 and torch.equal(run(pf), run(pf2))


def test_gradients_through_images():
    env = DroneEnv(DroneEnvConfig(res=32))
    s = make_sequence(env, np.random.default_rng(0), 8, 0.0)
    for name in ("systematic", "stopgrad"):
        net, tr = ObsNet(8, 2), VelocityTransition()
        pf = DronePF(net, n_particles=32, resample=name, transition=tr)
        F, o = pf.scores(torch.from_numpy(s["images"])[None].movedim(-1, -3).float() / 255)
        F.retain_grad()
        geom, pose = batch(s)
        r = pf(None, geom, pose, torch.Generator().manual_seed(0), F=F, outside=o)
        r["nll"][0, -1].backward(retain_graph=True)
        assert (F.grad[0, :6].abs().sum() > 0) == (name == "stopgrad")
        dpf_loss(r, torch.from_numpy(s["hidden"])[None], 2.0, pf.frame_loss(F, o, geom, pose), 0.1).backward()
        for m in (net, tr):
            g = [p.grad for p in m.parameters()]
            assert all(x is not None and torch.isfinite(x).all() for x in g) and sum(float(x.abs().sum()) for x in g) > 0


def test_training_sequences_show_the_robot_again_without_telling_where_it_is():
    """The robot leaves the obstacle in every sequence and is often seen again. While it is hidden, the drone is
    not at the robot but at one that could equally be it: a second imagined robot is in the view as often."""
    env, rng, g = DroneEnv(DroneEnvConfig(res=32)), np.random.default_rng(0), np.random.default_rng(1)
    again, true, other = [], [], []
    inside = lambda p: np.abs(np.asarray(p[:2]) - env.drone).max() < env.cfg.fov / 2
    for _ in range(40):
        seed = int(rng.integers(2 ** 31))
        u = env.hidden_path(seed, 280)
        ep = env.rollout(seed, 300, render=False, policy=lambda o: env.escort())
        under = np.array([env.visibility(p, p[:2])[1] > 0.5 for p in ep["pose"][:280]])
        assert (under == u).mean() > 0.97                                # same robot
        if not (u[:-1] & ~u[1:]).any():
            continue
        h = ~ep["visible"]
        again.append((h[:-1] & ~h[1:]).any())
        env.reset(seed, render=False)                                    # same episode, looking at the imagined robots
        for t in range(1, 300):
            env.step(env.escort(), render=False)
            if env._n_hid > 20 and t % 20 == 0:
                true.append(inside(env.dynamics.pose(env.robot)))
                other.append(inside(env.dynamics.pose(env.imagine(g))))
    assert len(again) >= 5 and np.mean(again) > 0.3
    assert abs(np.mean(true) - np.mean(other)) < 0.2 and np.mean(true) < 0.95


def test_state_is_position_and_velocity():
    """Without noise a particle moves straight at constant speed; the transition does not prefer a direction."""
    tr = VelocityTransition()
    torch.nn.init.normal_(tr.net[-1].weight, 0, 0.5)
    g = torch.Generator().manual_seed(0)
    X, z = torch.randn(4, 500, generator=g), torch.randn(2, 500, generator=g)
    a = 0.7
    rot = lambda p, q: (np.cos(a) * p - np.sin(a) * q, np.sin(a) * p + np.cos(a) * q)
    A = tr(*X, 0.1, *z)
    B = tr(*rot(*X[:2]), *rot(*X[2:]), 0.1, *z)                       # rotated input -> rotated output
    for got, want in zip(B, (*rot(*A[:2]), *rot(*A[2:]))):
        assert torch.allclose(got, want, atol=1e-5)
    still = VelocityTransition()(*X, 0.1, 0 * z[0], 0 * z[1])
    assert torch.allclose(torch.stack(still), torch.stack([X[0] + 0.1 * X[2], X[1] + 0.1 * X[3], X[2], X[3]]), atol=1e-5)
    assert DronePF(ObsNet(8, 2), n_particles=10).predict(torch.full((1, 10), 0.1).log(), torch.randn(1, 10, 4))[1].shape == (1, 10, 4)


def test_curriculum_counts_steps_until_the_robot_is_unseen_for_too_long():
    h = torch.rand(200, 40, generator=torch.Generator().manual_seed(0)) < 0.7
    for limit in (0, 2, 5):
        use, n = until_lost(h, limit), unseen_steps(h)
        for b in range(200):
            run, ok = 0, True
            for t in range(40):
                run = run + 1 if h[b, t] else 0
                ok = ok and (not limit or run <= limit)
                assert int(n[b, t]) == run and bool(use[b, t]) == ok
    got = [curriculum(s, 8, [2, 5, 10, 0], 1.0, 0.15) for s in range(1, 9)]
    assert [g[0] for g in got] == [2, 2, 5, 5, 10, 10, 0, 0]
    sd = [g[1] for g in got]
    assert sd[0] == 1.0 and sd[-1] == 0.15 and sd == sorted(sd, reverse=True)
    assert curriculum(3, 5, [0], 1.0, 0.15) == (0, 0.15)


def test_excluded_steps_and_the_wide_kernel_change_only_the_loss():
    s = make_sequence(DroneEnv(DroneEnvConfig(res=16)), np.random.default_rng(0), 40, 0.0, render=False)
    F, o = oracle_scores(s, 16)
    run = lambda pose, sd: DronePF(ObsNet(8, 2), n_particles=64)(None, geom, pose, torch.Generator().manual_seed(0), F=F, outside=o, kde_sd=sd)
    geom, pose = batch(s)
    far, use = pose.clone(), torch.arange(40)[None] < 25
    far[:, 25:] += 50
    h = torch.zeros(1, 40, dtype=torch.bool)
    a, b, wide = run(pose, None), run(far, None), run(pose, 1.0)
    assert dpf_loss(a, h, use=use) == dpf_loss(b, h, use=use) and dpf_loss(a, h) < dpf_loss(b, h)
    assert torch.equal(a["mean_xy"], wide["mean_xy"]) and not torch.equal(a["nll"], wide["nll"])


def test_proposer_share_follows_the_image_and_the_particles():
    """Robot seen and particles near: ~0. Seen and none near: ~1, new particles at the robot. Not seen: ~0."""
    pf, geom = DronePF(ObsNet(8, 2), n_particles=100, propose=32), torch.from_numpy(view_geom(np.zeros((1, 2)), 6.0, 48))
    c = (torch.arange(48) + 0.5) / 8 - 3
    d2 = (c[None] - 1.0) ** 2 + (-c[:, None] - 2.0) ** 2                              # robot at (1, 2)
    peak, none = (8 - 0.5 * d2 / 0.1 ** 2).clamp_min(-12)[None], torch.where(c[None] > 0, 0.0, -12.0).expand(48, 48)[None]
    g, logw = torch.Generator().manual_seed(0), torch.full((1, 100), -np.log(100))
    at = lambda x, y: torch.cat([torch.tensor([x, y]) + 0.1 * torch.randn(1, 100, 2, generator=g), torch.zeros(1, 100, 2)], -1)
    for F, o, X, lo, hi in ((peak, -12.0, at(1, 2), 0, 1e-3), (peak, -12.0, at(-2, -2), 0.99, 1), (peak, -12.0, at(9, 9), 0.99, 1),
                            (none, 0.0, at(1, 2), 0, 1e-3), (none, 0.0, at(9, 9), 0, 1e-3)):
        lw, Y, rho = pf.update(logw, X, F, torch.tensor([o]), geom, g)
        assert Y.shape == (1, 132, 4) and abs(float(lw.exp().sum()) - 1) < 1e-5 and lo <= float(rho) <= hi
        assert abs(float(lw[:, 100:].exp().sum() - rho)) < 1e-5
        if lo:
            assert (Y[0, 100:, :2] - torch.tensor([1.0, 2.0])).norm(dim=-1).max() < 0.6 and pf.nll_xy(lw, Y[..., 0], Y[..., 1], torch.tensor([[1.0, 2.0]])) < 0
    assert pf.predict(lw, Y, g)[1].shape == (1, 100, 4)


def test_proposer_brings_the_belief_back_and_is_trained():
    env, rng, vis = DroneEnv(DroneEnvConfig(res=48)), np.random.default_rng(3), {0: [], 32: []}
    for i in range(8):
        s = make_sequence(env, rng, 300, 1.0, render=False)
        F, o = oracle_scores(s, 48)
        h = s["hidden"]
        back = ~h & (np.cumsum(h) > 0)                                                # seen again
        for m in vis:
            with torch.no_grad():
                r = DronePF(ObsNet(8, 2), n_particles=256, propose=m)(None, *batch(s), torch.Generator().manual_seed(i), F=F, outside=o)
            vis[m] += r["err"][0].numpy()[back].tolist()
    assert len(vis[0]) > 50 and np.mean(vis[32]) < 0.3 and np.mean(vis[32]) < 0.5 * np.mean(vis[0])
    pf = DronePF(ObsNet(8, 2), n_particles=64, propose=16, resample="stopgrad")
    F, o = F[:, :60].clone().requires_grad_(), o[:, :60]
    geom, pose = (x[:, :60] for x in batch(s))
    pf(None, geom, pose + 4.0 * (torch.arange(60) > 30)[None, :, None], torch.Generator().manual_seed(0), F=F, outside=o)["nll"].mean().backward()
    assert torch.isfinite(F.grad).all() and torch.isfinite(pf.logit_eps.grad) and pf.logit_eps.grad != 0


def test_proposed_particles_without_weight_do_not_cost_particles():
    """Hidden robot: equal weights and a share of ~0 for the proposed ones. All n old particles must survive."""
    X, logw = torch.randn(2, 132, 4), torch.full((2, 132), -np.log(100.0))
    logw[:, 100:] = -30.0
    for name in ("systematic", "stopgrad"):
        pf = DronePF(ObsNet(8, 2), n_particles=100, propose=32, resample=name)
        lw, Y = pf.resample(torch.log_softmax(logw, 1), X, torch.Generator().manual_seed(0), 100)
        assert Y.shape == (2, 100, 4) and torch.allclose(lw.exp().sum(1), torch.ones(2)) and len(torch.unique(Y[0], dim=0)) >= 99
    for name in ("multinomial", "stratified", "residual", "soft", "ot"):
        pf = DronePF(ObsNet(8, 2), n_particles=100, propose=32, resample=name)
        lw, Y = pf.predict(torch.log_softmax(logw, 1), X)
        assert Y.shape == (2, 100, 4) and torch.allclose(lw.exp().sum(1), torch.ones(2), atol=1e-4)


def test_dead_zone_keeps_particles_outside_the_view():
    """Obstacle everywhere in the view, score 0.1 above "outside": no evidence, but 100 steps of it empty the outside."""
    X = torch.zeros(1, 2, 4)
    X[0, 1, 0] = 10.0                                              # particle 0 in the view, 1 outside
    F, o, geom = torch.full((1, 8, 8), 0.1), torch.zeros(1), torch.tensor([[-3.0, 3.0, 8 / 6, 8 / 6]])
    for dead, left in ((0.0, 5e-5), (0.3, 0.5)):
        pf, w = DronePF(torch.nn.Identity(), n_particles=2, dead=dead), torch.full((1, 2), -np.log(2.0))
        for _ in range(100):
            w, _, _ = pf.update(w, X, F, o, geom)
        assert abs(float(w.exp()[0, 1]) - left) < 1e-4
    seen = pf.update(torch.full((1, 2), -np.log(2.0)), X, F * 80, o, geom)[0]      # real evidence still decides
    assert float(seen.exp()[0, 0]) > 0.99


def test_network_in_chunks_gives_the_same_gradient():
    torch.manual_seed(0)
    pf, x, g = DronePF(ObsNet(width=8, depth=2)), torch.rand(2, 5, 3, 16, 16), []
    for chunk in (0, 3):
        pf.zero_grad()
        F, o = pf.scores(x, chunk)
        (F.square().mean() + o.sum()).backward()
        g.append(torch.cat([p.grad.flatten() for p in pf.net.parameters()]))
    assert torch.allclose(g[0], g[1], atol=1e-6)
