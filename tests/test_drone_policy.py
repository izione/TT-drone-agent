import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agv_occsim.drone_env import DroneEnv, DroneEnvConfig  # noqa: E402
from agv_occsim.drone_pf import DronePF  # noqa: E402
from agv_occsim.drone_policy import (BeliefPolicy, BeliefSummary, belief_nll, ClosedLoop, DPFLoop, EnvPolicy, cover_mass, entropy_gain,  # noqa: E402
                                     expected_gain, follow_mean, lost_paths, nll_loss, robot_paths, sample_beliefs, seen_again, view_loss)
from agv_occsim.obs_model import ObsNet  # noqa: E402


class PixelNet(torch.nn.Module):
    """Stand-in for a trained ObsNet: finds the black disc in the image, nothing else is given. Without a disc:
    low on everything that is seen, 0 on yellow (under an obstacle) and outside the view."""

    def __init__(self, fov=6.0, low=-12.0):
        super().__init__()
        self.fov, self.low = fov, low

    def forward(self, img):
        B, _, H, W = img.shape
        black = (img.amax(1) < 0.25).float()
        n = black.sum((1, 2))
        c = torch.arange(W, device=img.device) + 0.5
        u, v = (black * c).sum((1, 2)) / n.clamp_min(1), (black * c[:, None]).sum((1, 2)) / n.clamp_min(1)
        d2 = ((c - u[:, None])[:, None] ** 2 + (c - v[:, None])[:, :, None] ** 2) * (self.fov / W) ** 2
        seen = n > 0.4 * np.pi / 4 * (0.5 / self.fov * W) ** 2
        yellow = (img[:, 0] > 0.7) & (img[:, 2] < 0.4)
        F = torch.where(seen[:, None, None], (-0.5 * d2 / 0.1 ** 2).clamp_min(self.low), self.low * ~yellow)
        return F, self.low * seen.float()


def dpf_loop(T=80, B=4, n=256, net=None, **kw):
    env = DroneEnv(DroneEnvConfig(res=64))
    return DPFLoop(env, DronePF(net or PixelNet(), n_particles=n), **kw), robot_paths(env, np.random.default_rng(0), B, T)


def test_policy_flies_on_the_belief_of_the_dpf():
    """Image -> DPF -> belief -> command -> next image: the robot is tracked until it is first hidden."""
    loop, paths = dpf_loop(n=1000)                        # 256 are too few for the sharp turns
    with torch.no_grad():
        r = loop.run(follow_mean, paths, torch.Generator().manual_seed(0))
    e = (r["est"] - paths["pos"]).norm(dim=-1)
    for b in range(len(e)):
        u = paths["under"][b].numpy()
        first = int(np.argmax(u)) if u.any() else len(u)
        assert r["in_view"][b, :first].all() and e[b, :first].mean() < 0.15
    assert (r["drone"] - r["est"]).norm(dim=-1).mean() < 1.0


def test_estimation_error_of_the_dpf_trains_the_policy_and_optionally_the_filter():
    for learn in (False, True):
        loop, paths = dpf_loop(T=12, B=2, n=32, net=ObsNet(8, 2), learn_filter=learn)
        torch.manual_seed(0)
        pol = BeliefPolicy("velocity" if learn else "position")
        torch.nn.init.normal_(pol.head[-1].weight, std=0.01)
        r = loop.run(pol, paths, torch.Generator().manual_seed(0))
        nll_loss(r).backward()                                       # no helper loss: only through the belief
        used = [p for k, p in pol.named_parameters() if "mixture" not in k]    # that layer is for the pre-training only
        assert all(torch.isfinite(p.grad).all() for p in used)
        assert sum(float(p.grad.abs().sum()) for p in used) > 0
        g = [p.grad for m in (loop.pf.net, loop.pf.trans) for p in m.parameters()]
        assert all(x is not None and torch.isfinite(x).all() for x in g) if learn else all(x is None for x in g)


def test_gradient_substitute_does_not_change_the_belief():
    """The detector enters DPFLoop through its slope only: another detector gives the same belief."""
    est = []
    for low in (-6.0, -1.0):
        loop, paths = dpf_loop(T=40, B=2, n=64, low=low)
        with torch.no_grad():
            est.append(loop.run(follow_mean, paths, torch.Generator().manual_seed(0))["est"])
    assert torch.equal(*est)


def test_learned_policy_starts_as_the_baseline():
    env = DroneEnv()
    loop, paths = ClosedLoop(env, 64), robot_paths(env, np.random.default_rng(0), 3, 60)
    a, *rest = (loop.run(p, paths, torch.Generator().manual_seed(1))["drone"]
                for p in (follow_mean, BeliefPolicy("position"), BeliefPolicy("velocity")))
    assert all(torch.allclose(a, b, atol=1e-3) for b in rest)
    v = (a[:, 1:] - a[:, :-1]) / env.dt
    assert v.norm(dim=-1).max() < env.cfg.v_max + 1e-3
    assert (v[:, 1:] - v[:, :-1]).norm(dim=-1).max() < env.cfg.a_max * env.dt + 1e-3


def test_position_policy():
    """Target relative to the drone and limited; hovers at a fixed target; same output if everything is shifted."""
    torch.manual_seed(0)
    pol, g = BeliefPolicy(), torch.Generator().manual_seed(0)
    torch.nn.init.normal_(pol.head[-1].weight, std=0.5)
    b = (10 * torch.randn(5, 50, 2, generator=g), torch.randn(5, 50, 2, generator=g), torch.full((5, 50), 0.02))
    q, v = torch.randn(5, 2, generator=g), torch.randn(5, 2, generator=g)
    dq, gate, _ = pol.target(b, q, v)
    assert (dq.norm(dim=-1) <= pol.reach + 1e-4).all() and ((gate > 0) & (gate < 2)).all()
    shift = torch.tensor([7.0, -3.0])
    assert torch.allclose(pol((b[0] + shift, *b[1:]), q + shift, v), pol(b, q, v), atol=1e-4)
    env = DroneEnv()                                          # robot hidden: the drone flies to the target and stays
    T = 80
    p = dict(pos=torch.full((1, T, 2), 10.0), vel=torch.zeros(1, T, 2), under=torch.ones(1, T, dtype=torch.bool))
    goal = torch.tensor([[12.0, 9.0]])
    fixed = BeliefPolicy()
    fixed.target = lambda b, q, dq: (goal - q, torch.zeros(1, 1), torch.zeros(1, 2))
    x = ClosedLoop(env, 32).run(fixed, p, torch.Generator().manual_seed(0))["drone"][0]
    assert (x[-10:] - goal).norm(dim=-1).max() < 0.05


def test_batched_loop_matches_the_environment():
    """Same baseline command and same filter: the drone stays at the robot until it is first hidden."""
    env = DroneEnv()
    paths = robot_paths(env, np.random.default_rng(0), 8, 200)
    r = ClosedLoop(env, 300).run(follow_mean, paths, torch.Generator().manual_seed(0))
    for b in range(8):
        u = paths["under"][b].numpy()
        first = int(np.argmax(u)) if u.any() else len(u)
        assert r["in_view"][b, :first].all()
    x = env.rollout(0, 80, render=False, policy=EnvPolicy(follow_mean, env))["drone"]
    assert np.abs(x - env.rollout(0, 80, render=False)["drone"]).max() < 1e-3


def test_gradient_reaches_the_policy_through_the_drone_dynamics():
    """Finite difference of the loss along the gradient, short run with a fixed belief seed."""
    env = DroneEnv()
    loop, paths = ClosedLoop(env, 32), robot_paths(env, np.random.default_rng(0), 4, 12)
    paths["pos"] = paths["pos"] + torch.linspace(0, 3.2, 12)[None, :, None]      # leaves the view
    paths["under"][:, 1:] = True                                                 # belief does not depend on the drone
    loop.low = 0.0
    c = torch.zeros(2, requires_grad=True)
    f = lambda c: view_loss(loop.run(lambda b, q, dq: c.expand(len(q), 2), paths, torch.Generator().manual_seed(0))["margin"])
    f(c).backward()
    e = 1e-2
    num = torch.stack([(f(d) - f(-d)) / (2 * e) for d in torch.eye(2) * e]).detach()
    assert c.grad.abs().max() > 1e-4 and torch.allclose(c.grad, num, rtol=0.1, atol=1e-4)


def test_estimation_error_gives_a_gradient_through_the_filter():
    """Robot at the border of the view: the estimate improves when the drone moves towards it."""
    env = DroneEnv()
    loop, T = ClosedLoop(env, 200), 20
    x = torch.linspace(0, 3.3, T)
    pos = torch.stack([10 + x, torch.full((T,), 6.0)], -1).expand(16, T, 2).clone()
    vel = torch.tensor([3.3 / (T - 1) / env.dt, 0.0]).expand(16, T, 2)
    loop.ob = torch.zeros(1, 4) - 100                                            # no obstacles
    c = torch.zeros(2, requires_grad=True)
    r = loop.run(lambda b, q, dq: c.expand(len(q), 2), dict(pos=pos, vel=vel, under=torch.zeros(16, T, dtype=torch.bool)),
                 torch.Generator().manual_seed(0))
    nll_loss(r).backward()
    assert torch.isfinite(c.grad).all() and c.grad[0] < -1e-3 and abs(c.grad[1]) < abs(c.grad[0])


def test_cover_mass_goes_to_a_mode_not_to_the_empty_middle():
    pos = torch.cat([torch.zeros(1, 60, 2) + torch.tensor([-8.0, 0]), torch.zeros(1, 40, 2) + torch.tensor([8.0, 0])], 1)
    b = (pos, torch.zeros_like(pos), torch.full((1, 100), 0.01))
    q = torch.zeros(1, 2)
    assert abs(float(follow_mean(b, q, q)[0, 0]) + 1.6) < 1e-3 and float(cover_mass(b, q, q)[0, 0]) < -7.9


@pytest.mark.parametrize("count_miss", [False, True])
def test_entropy_gain_flies_to_the_informative_mode(count_miss):
    """Two separate modes: to the heavier one, not to the empty middle. One compact mode: centred above it."""
    g, q = torch.Generator().manual_seed(0), torch.zeros(1, 2)
    e = 0.3 * torch.randn(1, 100, 2, generator=g)
    side = torch.where(torch.arange(100) < 70, -8.0, 8.0)
    pos = e + torch.stack([side, torch.zeros(100)], -1)
    b = (pos, torch.zeros_like(pos), torch.full((1, 100), 0.01))
    a = 1.3 * entropy_gain(b, q, q, count_miss)[0]
    assert (a - torch.tensor([-8.0, 0.0])).abs().max() < 0.3
    v = torch.tensor([1.0, 0.0]).expand(1, 100, 2)                        # moves with the robot when above it
    assert torch.allclose(entropy_gain((e, v, b[2]), e.mean(1), q, count_miss), v[:, 0], atol=1e-3)


def test_expected_gain_with_misses_is_the_mutual_information():
    """Belief N(0, S^2 I): known result if everything, nothing or exactly one half is seen."""
    r, s, S = 0.05, 0.2, 1.0
    x = S * torch.randn(1, 3000, 2, generator=torch.Generator().manual_seed(0))
    ins = torch.stack([torch.ones(3000), torch.zeros(3000), (x[0, :, 0] > 0).float()])[None]
    full = np.log((S ** 2 + s ** 2 + r ** 2) / r ** 2)
    out = expected_gain(x, ins, True, r, s)[0]
    assert torch.allclose(out, torch.tensor([full, 0, full / 2 + np.log(2) / 2]).float(), atol=0.15)


def test_expected_gain_of_the_paper_is_its_equations_written_out():
    """Eqs. (10), (11), (13) of arXiv 2402.00671 with loops; N_M = 1, measurement = particle."""
    n, r, s = 6, 0.3, 0.4
    x = torch.randn(1, n, 2, generator=torch.Generator().manual_seed(0))
    ins = torch.tensor([[[1, 1, 0, 1, 0, 1.0]]])
    N = lambda a, b, sd: float(torch.exp(-0.5 * ((a - b) ** 2).sum() / sd ** 2) / (2 * np.pi * sd ** 2))
    p, w = x[0], 1 / n
    f = [sum(N(p[i], p[j], s) * w for j in range(n)) for i in range(n)]
    h_pred, eer = -sum(np.log(f[i]) * w for i in range(n)), 0.0
    for m in range(n):
        L = [N(p[m], p[i], r) for i in range(n)]
        Z = sum(L) * w
        h = np.log(Z) - sum(np.log(L[i] * f[i]) * L[i] * w / Z for i in range(n))
        eer += w * (h_pred - h if ins[0, 0, m] else 0.0)
    assert abs(float(expected_gain(x, ins, False, r, s)[0, 0]) - eer) < 1e-4


def test_belief_nll():
    """Equals the NLL of the DPF near the belief, is bounded far away, and unlike the entropy depends on the truth."""
    g = torch.Generator().manual_seed(0)
    x, w = 0.2 * torch.randn(1, 500, 2, generator=g), torch.full((1, 500), 1 / 500)
    near, far, A = torch.zeros(1, 2), torch.full((1, 2), 10.0), 300.0
    ref = DronePF(PixelNet()).nll_xy(w.log(), x[..., 0], x[..., 1], near)
    assert torch.allclose(belief_nll(w, x, near, A), ref, atol=0.02)
    assert 10 < float(belief_nll(w, x, far, A)) < 10.4
    wide = float(belief_nll(w, 10 * x, near, A))
    assert float(belief_nll(w, x, near, A)) < wide < float(belief_nll(w, x, far, A))     # right < unsure < surely wrong


def test_image_policy_remembers_only_while_the_robot_is_out_of_sight():
    torch.manual_seed(0)
    pol = BeliefPolicy(image=True, slots=3, every=2).eval()
    torch.nn.init.normal_(pol.head[-1].weight, std=0.5)
    b, z = (torch.zeros(1, 5, 2), torch.zeros(1, 5, 2), torch.full((1, 5), 0.2)), torch.zeros(1, 2)
    A, B = torch.rand(2, 1, 3, 64, 64)
    def last(*frames, at=0.0):
        pol.start(1)
        return [pol(b, z + (at if k < len(frames) - 1 else 0), z, i, torch.tensor([s])) for k, (i, s) in enumerate(frames)][-1]
    same = lambda a, b: torch.allclose(a, b, atol=1e-4)
    assert not same(last((A, False)), last((B, False)))                               # sees
    assert not same(last((A, False), (B, False)), last((B, False), (B, False)))       # remembers what it saw ...
    assert not same(last((A, False), (B, False)), last((A, False), (B, False), at=3.0))  # ... and where
    assert same(last((A, True), (B, True)), last((B, True), (B, True)))               # robot in sight: nothing kept
    assert same(last((A, False), (B, True)), last((B, True)))                         # found again: emptied
    pol.start(2)
    b2, z2 = [torch.cat([a, a]) for a in b], torch.zeros(2, 2)
    for t in range(9):                                                                # 9 steps: stored at 0, 2, 4, 6, 8
        pol(b2, z2 + t, z2, torch.cat([A, B]), torch.tensor([False, t < 7]))
    assert sorted(pol.mem["place"][0, :, 0].tolist()) == [4, 6, 8] and pol.mem["used"].sum(1).tolist() == [3, 1]
    assert pol.mem["place"][1][pol.mem["used"][1]].tolist() == [[7, 7]]
    assert (pol.mem["age"][0] == 8 - pol.mem["place"][0, :, 0]).all()


def test_filter_recognises_the_robot_in_the_image():
    """``sees_robot`` from the scores alone agrees with the simulator, also in front of and under obstacles."""
    loop, paths = dpf_loop(T=250, B=6, n=64)
    seen, truth = [], []
    class Above:                                                         # flies over the robot, 2 m beside it
        t = 0
        def __call__(self, b, q, dq):
            if self.t:
                seen.append(loop.seen)
            self.t += 1
            return (paths["pos"][:, self.t] + 2.0 - q) / 0.1
    with torch.no_grad():
        r = loop.run(Above(), paths, torch.Generator().manual_seed(0))
    seen = torch.stack(seen, 1)
    assert (seen == r["visible"][:, 1:-1]).float().mean() > 0.97 and 0.1 < seen.float().mean() < 0.95


def test_mirrored_worlds_match_mirrored_images():
    """``sym`` shows the network exactly what it would get in the mirrored world, and turns its answer back."""
    torch.manual_seed(0)
    pol = BeliefPolicy(image=True)
    torch.nn.init.normal_(pol.head[-1].weight, std=0.5)
    b, q, v = (torch.randn(8, 9, 2), torch.randn(8, 9, 2), torch.full((8, 9), 1 / 9)), torch.zeros(8, 2), torch.randn(8, 2)
    img = torch.zeros(8, 3, 64, 64)
    x, y = 1.7, -0.8                                                     # a white dot at (x, y) m from the centre
    dot = lambda x, y: (slice(None), int(32 - y * 64 / 6), int(32 + x * 64 / 6))
    for i in range(8):
        img[i][dot(x, y)] = 1
    pol.start(8)
    pol.sym = torch.cartesian_prod(*[torch.tensor([False, True])] * 3)
    turned = pol._turn(torch.tensor([[x, y]]).expand(8, 2))
    for i in range(8):
        r, c = divmod(int(pol._turn_image(img)[i, 0].argmax()), 64)
        assert abs((c + 0.5 - 32) * 6 / 64 - turned[i, 0]) < 0.15 and abs((32 - r - 0.5) * 6 / 64 - turned[i, 1]) < 0.15
    assert len({tuple(np.round(t, 3)) for t in turned.tolist()}) == 8 and torch.allclose(pol._turn(turned, True), torch.tensor([[x, y]]).expand(8, 2))
    no = torch.zeros(8, dtype=torch.bool)
    out, args = pol(b, q, v, img, no), ((pol._turn(b[0]), pol._turn(b[1]), b[2]), q, pol._turn(v), pol._turn_image(img), no)
    want = pol._turn(out)
    pol.mem = pol.sym = None
    assert torch.allclose(pol(*args), want, atol=1e-4)


@pytest.mark.parametrize("dpf", [False, True])
def test_image_policy_in_the_loop(dpf):
    """Starts as follow_mean, gets a gradient into image encoder and memory."""
    if dpf:
        loop, paths = dpf_loop(T=12, B=2, n=32, horizon=5)
    else:
        env = DroneEnv(DroneEnvConfig(res=64))
        loop, paths = ClosedLoop(env, 32, horizon=5), robot_paths(env, np.random.default_rng(0), 2, 12)
    pol = BeliefPolicy(image=True)
    r = loop.run(pol, paths, torch.Generator().manual_seed(0))
    if dpf:                                                              # untrained: same path as the baseline
        assert (r["drone"][:, -1] - r["est"][:, -1]).norm(dim=-1).max() < 1.0
    torch.nn.init.normal_(pol.head[-1].weight, std=0.01)
    r = loop.run(pol, paths, torch.Generator().manual_seed(0))
    (nll_loss(r) + view_loss(r["margin"])).backward()
    assert all(torch.isfinite(p.grad).all() for k, p in pol.named_parameters() if "mixture" not in k)
    assert pol.eye[0].weight.grad.abs().sum() > 0 and pol.summary.token[0].weight.grad.abs().sum() > 0
    env = loop.env
    x = env.rollout(0, 5, policy=EnvPolicy(BeliefPolicy(image=True), env))["drone"]
    assert np.abs(x - env.rollout(0, 5, render=False)["drone"]).max() < 1e-3


def test_episodes_that_start_with_the_robot_out_of_sight():
    """Every robot is hidden from step ``lead`` on; the warm-up is the same flight, only without gradient and result."""
    env = DroneEnv(DroneEnvConfig(res=64))
    p = lost_paths(env, np.random.default_rng(0), 6, 90, lead=30)
    first = p["under"].int().argmax(1)
    assert p["pos"].shape == (6, 90, 2) and p["under"].any(1).all() and (first <= 30).all() and (first == 30).any()
    assert (p["pos"][:, 1:] - p["pos"][:, :-1]).norm(dim=-1).max() < 0.2                       # one uninterrupted drive
    pol = BeliefPolicy(image=True).eval()
    torch.nn.init.normal_(pol.head[-1].weight, std=0.05)
    run = lambda warm: ClosedLoop(env, 32).run(pol, p, torch.Generator().manual_seed(0), warm)
    a, b = run(0), run(60)
    for k in ("drone", "margin", "est", "nll", "visible"):
        assert b[k].shape[1] == 30 and torch.equal(a[k][:, 60:], b[k])
    (nll_loss(b) + view_loss(b["margin"])).backward()
    assert all(torch.isfinite(x.grad).all() for k, x in pol.named_parameters() if "mixture" not in k) and pol.eye[0].weight.grad.abs().sum() > 0 and pol.passed[0].weight.grad.abs().sum() > 0
    push = torch.zeros(90, 2, requires_grad=True)                        # one command per step: none of the warm-up counts
    n = iter(range(90))
    view_loss(ClosedLoop(env, 32).run(lambda b, q, dq: follow_mean(b, q, dq) + push[next(n)], p, torch.Generator().manual_seed(0), 60)["margin"]).backward()
    assert push.grad[:59].abs().max() == 0 and push.grad[59:80].abs().sum() > 0


def test_seen_again():
    u, v = torch.zeros(3, 300, dtype=torch.bool), torch.zeros(3, 300, dtype=torch.bool)
    u[:, 50:100] = True                                                  # leaves the obstacle at step 100
    v[0, 150:] = True                                                    # found after 5 s
    v[1, 250:] = True                                                    # too late
    v[2, 100:] = True                                                    # was in view all the time: does not count
    assert seen_again(v, u) == 0.5 and np.isnan(seen_again(v[2:], u[2:]))


def test_belief_summary_reads_the_distribution_not_the_particle_count():
    torch.manual_seed(0)
    net, rel, vel = BeliefSummary(32), 3 * torch.randn(2, 40, 2), torch.randn(2, 40, 2)
    w = torch.softmax(torch.randn(2, 40), 1)
    out, p = net(rel, vel, w), torch.randperm(40)
    same = lambda a, b: torch.allclose(a, b, atol=1e-5)
    assert out.shape == (2, 8, 32) and same(net(rel[:, p], vel[:, p], w[:, p]), out)            # order
    twice = lambda a: torch.cat([a, a], 1)
    assert same(net(twice(rel), twice(vel), twice(w) / 2), out)                                 # copies sharing the weight
    zero = torch.cat([w, torch.zeros(2, 40)], 1)
    assert same(net(torch.cat([rel, 50 + rel], 1), twice(vel), zero), out)                      # weight 0: not there
    far = rel.clone()
    far[:, :1] += 20.0                                                                          # one particle of 3 %
    w = torch.full((2, 40), 0.97 / 39)
    w[:, 0] = 0.03
    assert (net(far, vel, w) - net(rel, vel, w)).abs().max() > 1e-2


def test_belief_summary_learns_to_keep_two_branches():
    """Trained alone on beliefs with two branches at varying places, its mixture beats the best single Gaussian."""
    torch.manual_seed(0)
    def batch(B=64, N=64):
        c = 9 * torch.rand(B, 2, 2) - 4.5
        side = (torch.rand(B, N) < 0.3).long()
        return c.gather(1, side[..., None].expand(-1, -1, 2)) + 0.3 * torch.randn(B, N, 2), 0.2 * torch.randn(B, N, 2), torch.full((B, N), 1 / N)
    net = BeliefSummary(32)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(400):
        opt.zero_grad()
        net.loss(*batch()).backward()
        opt.step()
    rel, vel, w = batch(256)
    x = torch.cat([rel / 3, vel], -1)
    one = (torch.log(x.std(1)) + 0.5 * np.log(2 * np.pi) + 0.5).sum(-1).mean()                  # cross entropy of one Gaussian
    with torch.no_grad():
        assert net.loss(rel, vel, w) < one - 0.5
    rel, vel, w = sample_beliefs(DroneEnv(), np.random.default_rng(0), torch.Generator().manual_seed(0), 2, 60, 32)
    assert rel.shape == (12, 32, 2) and torch.isfinite(net.loss(rel, vel, w))
