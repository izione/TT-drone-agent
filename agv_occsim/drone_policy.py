"""Drone policies that make the estimate of the robot's state accurate and stable.

    (dq, gate) = pi(b_t, drone velocity)      where to look from, relative to the drone
    a_t = limit(gain dq + gate v_est, v_max)  velocity command of a fixed controller
b_t = {(x, y, vx, vy, weight)}, v_est = belief mean of the robot's velocity.

Objective: the negative log-likelihood of the robot's true position under the belief b_t (``belief_nll``), as in
the training of the DPF. Not its entropy: a narrow belief at a wrong place has low entropy but a high NLL.
Keeping the robot in the image is the means, not the goal. Obstacles are roofs and the camera looks straight down, so the drone's position decides
about "inside the view" only, not about "under an obstacle".

Learning without RL: the robot's motion does not depend on the drone and the drone's dynamics are
known, so for a given robot trajectory the loss is differentiated along (``ClosedLoop``)
    target -> command -> drone position -> what is seen -> particle weights -> NLL of the true position (``nll_loss``)
and, as a helper, command -> drone position -> robot inside the view (``view_loss``).
"Seen" is a step function: the forward pass uses it as it is, the backward pass the slope of a sigmoid
of the distance to the border (straight-through, biased). Resampling keeps the weight gradient as
dpf.py's "stopgrad". The true state is used in the losses only, never as an input.

Where the belief comes from:
  DPFLoop      the differentiable PF (drone_pf.DronePF) on rendered images: the actual system
  ClosedLoop   a batched version of drone_tracker.TrackerPF with a simulated detector: fast, no images
               and no trained network needed

Policies, all called as policy(belief, drone, drone_v) -> command (B, 2); belief = (pos (B, N, 2),
vel (B, N, 2), w (B, N)):
  follow_mean    fly to the belief mean (baseline, = drone_env policy "pf")
  cover_mass     fly to the place whose view contains the largest share of the belief (no learning)
  entropy_gain   fly to the place whose image is expected to reduce the entropy of the belief most (no learning)
  BeliefPolicy   learned; starts as follow_mean; with image = True it also gets the current image and whether
                 the filter recognises the robot in it (4th and 5th argument)
"""
from __future__ import annotations

from itertools import count, islice

import numpy as np
import torch
from torch import nn

from .drone_env import OBSTACLES, DroneEnv
from .drone_pf import DronePF, view_geom
from .drone_tracker import MotionGuess, move


def limit(c, m: float):
    """Scale vectors longer than m down to m."""
    return c * (m / c.norm(dim=-1, keepdim=True).clamp_min(m))


def follow_mean(belief, drone, drone_v):
    pos, vel, w = belief
    return (w[..., None] * (pos + vel)).sum(1) - drone


def _systematic(w, m: int):
    """m indices per row, drawn evenly over the weights (no randomness)."""
    u = ((torch.arange(m, device=w.device) + 0.5) / m).expand(len(w), m).contiguous()
    return torch.searchsorted(w.cumsum(1), u).clamp_max(w.shape[1] - 1)


def cover_mass(belief, drone, drone_v, half: float = 3.0, edge: float = 0.5, m: int = 64, cost: float = 0.01):
    """Candidates: m particles (systematic over the weights) and the mean. Score: belief inside the view
    without its outer ``edge`` metres, minus ``cost`` per metre of flight."""
    pos, vel, w = belief
    i = _systematic(w, m)
    c = torch.cat([pos.gather(1, i[..., None].expand(-1, -1, 2)), (w[..., None] * pos).sum(1, True)], 1)
    inside = (pos[:, None] - c[:, :, None]).abs().amax(-1) < half - edge
    score = (inside * w[:, None]).sum(-1) - cost * (c - drone[:, None]).norm(dim=-1)
    k = score.argmax(1)
    b = torch.arange(len(w), device=w.device)
    W = inside[b, k] * w                                          # centre and velocity of the covered part
    W = W / W.sum(1, True).clamp_min(1e-9)
    return (W[..., None] * (pos + vel)).sum(1) - drone


def expected_gain(x, inside, count_miss: bool, r: float, s: float):
    """EER (B, C) in nat of C waypoints, see ``entropy_gain``. x (B, n, 2): predicted particles; inside (B, C, n)."""
    n = x.shape[1]
    if count_miss:
        V = s * s + r * r                                                   # measurement z ~ N(x_i, V I): 4 points with
        z = x[:, :, None] + (2 * V) ** 0.5 * x.new_tensor([[1, 0], [-1, 0], [0, 1], [0, -1]])   # the same variance
        logp = torch.logsumexp(-((z[:, :, :, None] - x[:, None, None]) ** 2).sum(-1) / (2 * V), 3) - np.log(2 * np.pi * V * n)
        info = -np.log(2 * np.pi * np.e * r * r) - logp.mean(2)             # E log p(z | position) - E log p(z)
        miss = 1 - inside.mean(-1)
        return (inside * info[:, None]).mean(-1) - torch.special.xlogy(miss, miss)
    d2 = ((x[:, :, None] - x[:, None]) ** 2).sum(-1)
    logn = lambda var: -d2 / (2 * var) - np.log(2 * np.pi * var)            # log N(x_i; x_j, var I)
    logf = torch.logsumexp(logn(s * s), 2) - np.log(n)                      # predicted density at x_i
    ll = logn(r * r)                                                        # measurement i, particle j
    after = torch.logsumexp(ll, 2) - np.log(n) - (torch.softmax(ll, 2) * (ll + logf[:, None])).sum(2)       # (10)
    return (inside * (-logf.mean(1, True) - after)[:, None]).mean(-1)


@torch.no_grad()
def entropy_gain(belief, drone, drone_v, count_miss: bool = False, h: float = 1.3, n: int = 100, half: float = 3.0,
                 edge: float = 0.5, r: float = 0.05, s: float = 0.2, cost: float = 0.01):
    """Expected entropy reduction (EER) guidance after Pulido et al., arXiv 2402.00671, eqs. (10)-(14): the waypoint
    for the time ``h`` (s) ahead is argmax EER, chosen anew in every step.

    n particles x_i (even over the weights) are moved h seconds with their velocity; x_i is also the predicted
    measurement, taken if x_i is inside the view of the waypoint. p(x_i | x_j now) = N(x_i; x_j, s^2 I), measurement
    noise r. Entropy of the robot's position only.
      count_miss False  as in the paper: particle estimate (10) of the entropy after a measurement; without a
                        measurement the entropy stays that of the prediction (11)
      count_miss True   mutual information of position and image: "not seen" is an outcome too, with probability P it
                        adds -P log P. This is what a filter like ours, which uses "not seen", can gain.
    Not given in the paper, chosen here: candidates = the x_i and their mean; ``cost`` (nat per metre of flight)
    decides between equal candidates; the drone flies to the centre of the covered particles, at the speed that
    reaches it in h seconds; obstacles are unknown to the planner, so it expects to see particles under a roof."""
    pos, vel, w = belief
    i = _systematic(w, n)[..., None].expand(-1, -1, 2)
    x = pos.gather(1, i) + h * vel.gather(1, i)                             # (B, n, 2), equal weights 1 / n
    c = torch.cat([x, x.mean(1, True)], 1)
    inside = ((x[:, None] - c[:, :, None]).abs().amax(-1) < half - edge).float()   # (B, candidate, particle)
    eer = expected_gain(x, inside, count_miss, r, s)
    k = (eer - cost * (c - drone[:, None]).norm(dim=-1)).argmax(1)
    W = inside[torch.arange(len(w), device=w.device), k]
    return ((W[..., None] * x).sum(1) / W.sum(1, True) - drone) / h


class BeliefSummary(nn.Module):
    """All N weighted particles -> ``latents`` vectors (B, M, hidden). M learned questions q_m read the particles by attention,
        attention of question m to particle i  ~  w_i exp(q_m . k_i),
    so different questions can look at different branches of the belief. Because of the factor w_i the result depends on the
    distribution, not on how many particles represent it: splitting a particle into copies that share its weight changes
    nothing. M x N instead of N x N products.

    ``loss`` trains it alone: a mixture of M Gaussians read off the M vectors has to describe the particles,
    - sum_i w_i log q(x_i), the cross entropy between belief and mixture. Needs particles only, no images."""

    def __init__(self, hidden: int = 64, latents: int = 8, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.token = nn.Sequential(nn.Linear(6, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.ask = nn.Parameter(torch.randn(latents, hidden))
        self.key, self.value, self.out = (nn.Linear(hidden, hidden) for _ in range(3))
        self.mixture = nn.Linear(hidden, 9)                           # weight, mean, log sd of (position / 3 m, velocity)

    def forward(self, rel, vel, w):
        """rel, vel (B, N, 2): position relative to the drone, velocity; w (B, N)."""
        t = self.token(torch.cat([rel / 3.0, vel, (rel + 2.0 * vel) / 3.0], -1))     # now, velocity, in 2 s
        cut = lambda a: a.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        q = cut(self.ask.expand(len(rel), -1, -1))
        h = nn.functional.scaled_dot_product_attention(q, cut(self.key(t)), cut(self.value(t)),
                                                       attn_mask=torch.log(w.clamp_min(1e-30))[:, None, None])
        return self.out(h.transpose(1, 2).flatten(2)) + self.ask

    def loss(self, rel, vel, w):
        o, x = self.mixture(self(rel, vel, w)), torch.cat([rel / 3.0, vel], -1)
        sd = o[..., 5:].clamp(-3.5, 3.0)
        z = (x[:, :, None] - o[:, None, :, 1:5]) * torch.exp(-sd)[:, None]
        lp = torch.log_softmax(o[..., 0], -1)[:, None] - (0.5 * z ** 2 + sd[:, None] + 0.5 * np.log(2 * np.pi)).sum(-1)
        return -(w * torch.logsumexp(lp, -1)).sum(1).mean()


class BeliefPolicy(nn.Module):
    """Learned policy. The belief enters twice: as the weighted mean of the encoded particles, and as the vectors of
    ``BeliefSummary`` (all particles, several branches stay separate), read by attention from the present situation. All positions are relative to the drone: no absolute position, i.e. no map.

    action = "position" (default): the network chooses where to look from, a target dq relative to the drone
    (|dq| <= ``reach`` m), and how much of the robot's estimated velocity to add (``gate`` in (0, 2)); a fixed
    controller turns both into the velocity command
        a = limit(gain * dq + gate * v_est, v_max)
    The target is chosen anew in every step. action = "velocity": the network outputs the command (comparison).
    Both start as follow_mean: dq = belief mean - drone (cut to ``reach``), gate = 1.

    image = True: the policy also sees the drone's current image, so that it can follow the edge of an obstacle or a road
    when the belief does not say where the robot is. In the middle of an obstacle the image has one colour only, so
    there is a memory, read by attention. The query is the present situation; it looks at
        places passed      one image feature per ``every`` steps since the robot was last seen, with the place
                           relative to the drone's present position and the age; at most ``slots`` (52 x 10 steps = 52 s), the oldest is dropped
        places predicted   the vectors of BeliefSummary (without image = True the only ones)
    The memory of places is empty while the robot is seen. Entries are not overwritten, so 18 s without the
    robot do not blur them, and each is one attention step away from the output: no gradient through time is needed.
    Such a policy is called with two more arguments: the image (B, 3, H, W) in [0, 1] and seen (B,) bool, the filter's own judgement
    (not the truth). ``start`` must be called before every episode. What it can learn about the map: there is
    only one, and landmarks can be recognised. In training mode every episode is therefore shown in one of the 8
    mirrored or rotated versions of the world (``sym``), so "at this obstacle go east" cannot be learned; the shapes
    themselves still can."""

    def __init__(self, action: str = "position", hidden: int = 64, v_max: float = 2.0, reach: float = 6.0,
                 gain: float = 1.0, image: bool = False, slots: int = 52, every: int = 10, latents: int = 8):
        super().__init__()
        if action not in ("position", "velocity"):
            raise ValueError("action: position | velocity")
        self.args = dict(action=action, hidden=hidden, v_max=v_max, reach=reach, gain=gain, image=image, slots=slots, every=every, latents=latents)
        self.slots, self.every = slots, every
        self.action, self.v_max, self.reach, self.gain, self.image = action, v_max, reach, gain, image
        self.enc = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden + 6 + hidden * image, hidden), nn.SiLU(), nn.Linear(hidden, 3 if action == "position" else 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.mem = self.sym = None
        self.summary = BeliefSummary(hidden, latents)
        self.query = nn.Linear(hidden + 6 + hidden * image, hidden)
        self.attention = nn.MultiheadAttention(hidden, 4, batch_first=True)
        if image:
            c = [m for a, b in ((3, 8), (8, 16), (16, 32)) for m in (nn.Conv2d(a, b, 3, 2, 1), nn.GroupNorm(4, b), nn.SiLU())]
            self.eye = nn.Sequential(*c, nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(512, hidden), nn.SiLU())
            self.passed = nn.Sequential(nn.Linear(hidden + 3, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def start(self, B: int, gen=None):
        """Call before an episode: empties the memory; in training mode draws the mirror images of the episodes."""
        self.mem = self.sym = None
        if self.image and self.training:
            p = next(self.parameters())
            self.sym = torch.rand(B, 3, device=p.device, generator=gen) < 0.5       # mirror x, mirror y, swap x and y

    def cut(self):
        """Ends the backward pass through the memory here."""
        if self.mem:
            self.mem = {k: a.detach() for k, a in self.mem.items()}

    def _remember(self, feature, drone, seen):
        """Empties the memory of the episodes in which the robot is seen; in the others stores every ``every``-th step."""
        B, K = len(drone), self.slots
        if self.mem is None:
            self.mem = dict(feature=feature.new_zeros(B, K, feature.shape[1]), place=drone.new_zeros(B, K, 2),
                            age=drone.new_zeros(B, K), used=torch.zeros(B, K, dtype=torch.bool, device=drone.device),
                            steps=torch.zeros(B, dtype=torch.long, device=drone.device))
        m = self.mem
        steps = torch.where(seen, 0, m["steps"])                      # steps out of sight before this one
        slot = torch.arange(K, device=drone.device) == (steps // self.every % K)[:, None]
        new = slot & (~seen & (steps % self.every == 0))[:, None]
        self.mem = dict(feature=torch.where(new[..., None], feature[:, None], m["feature"]),
                        place=torch.where(new[..., None], drone.detach()[:, None], m["place"]),
                        age=torch.where(new, 0.0, m["age"] + 1), used=(m["used"] & ~seen[:, None]) | new,
                        steps=torch.where(seen, 0, steps + 1))

    def _recall(self, f, rel, vel, w, drone):
        """What the present situation f finds in the places passed and predicted, (B, hidden)."""
        new = self.summary(self._turn(rel.detach()), self._turn(vel.detach()), w)
        look = lambda t, skip=None: self.attention(self.query(f)[:, None], t, t, key_padding_mask=skip, need_weights=False)[0][:, 0]
        if not self.image:
            return look(new)
        m = self.mem
        old = self.passed(torch.cat([m["feature"], self._turn(m["place"] - drone.detach()[:, None]) / 6.0, m["age"][..., None] / 100], -1))
        skip = torch.cat([~m["used"], torch.zeros_like(new[..., 0], dtype=torch.bool)], 1)
        return look(torch.cat([old, new], 1), skip)

    def _turn(self, a, back: bool = False):
        """Vectors (B, ..., 2) into the mirrored world of the episode, or back."""
        if self.sym is None:
            return a
        s = self.sym.view(len(a), *[1] * (a.dim() - 2), 3)
        flip = 1 - 2 * s[..., :2].float()
        return torch.where(s[..., 2:], a.flip(-1), a) * flip if back else (lambda b: torch.where(s[..., 2:], b.flip(-1), b))(a * flip)

    def _turn_image(self, m):
        if self.sym is None:
            return m
        s = self.sym[:, :, None, None, None]
        m = torch.where(s[:, 0], m.flip(-1), m)
        m = torch.where(s[:, 1], m.flip(-2), m)
        return torch.where(s[:, 2], m.transpose(-1, -2).flip(-1, -2), m)

    def _net(self, belief, drone, drone_v, image=None, seen=None):
        """belief mean relative to the drone and v_est in the world, network output in the mirrored world."""
        pos, vel, w = belief
        rel = pos - drone[:, None]
        mean, v_est = limit((w[..., None] * rel).sum(1), self.reach), (w[..., None] * vel).sum(1)
        h = self.enc(torch.cat([self._turn(rel) / 3.0, self._turn(vel)], -1))
        f = torch.cat([(w[..., None] * h).sum(1), self._turn(drone_v), self._turn(mean) / 3.0, self._turn(v_est)], -1)
        if self.image:
            e = self.eye(self._turn_image(image) * 2 - 1)
            self._remember(e, drone, seen)
            f = torch.cat([f, e], -1)
        f = torch.cat([f, self._recall(f, rel, vel, w, drone)], -1)
        return mean, v_est, self.head(f)

    def target(self, belief, drone, drone_v, image=None, seen=None):
        """(dq (B, 2), gate (B, 1), v_est (B, 2)) of the position policy; drone + dq = place it wants to look from."""
        mean, v_est, o = self._net(belief, drone, drone_v, image, seen)
        return limit(mean + 2 * self.reach * self._turn(torch.tanh(o[:, :2]), True), self.reach), 2 * torch.sigmoid(o[:, 2:]), v_est

    def forward(self, belief, drone, drone_v, image=None, seen=None):
        if self.action == "position":
            dq, gate, v_est = self.target(belief, drone, drone_v, *(() if image is None else (image, seen)))
            return limit(self.gain * dq + gate * v_est, self.v_max)
        mean, v_est, o = self._net(belief, drone, drone_v, image, seen)
        return limit(limit(mean + v_est, self.v_max) + 2 * self.v_max * self._turn(torch.tanh(o), True), self.v_max)


def _drive(env: DroneEnv, rng):
    """Endless: position (2,), velocity (2,), "under an obstacle" of one robot; not hidden at the start."""
    while True:
        x = env.dynamics.sample_initial(rng)
        p = env.dynamics.pose(x)
        if env.visibility(p, np.array(p[:2]))[2] == 1:
            break
    while True:
        p = env.dynamics.pose(x)
        out = p[:2], env.dynamics.speed(x) * np.array([np.cos(p[2]), np.sin(p[2])]), env.visibility(p, np.array(p[:2]))[1] > 1 - env.cfg.vis_thresh
        x = env.dynamics.sample_next(x, rng)
        yield out


def _stack(rows) -> dict:
    P, V, H = (np.array([[s[k] for s in r] for r in rows]) for k in range(3))
    return dict(pos=torch.from_numpy(P.astype(np.float32)), vel=torch.from_numpy(V.astype(np.float32)), under=torch.from_numpy(H))


def robot_paths(env: DroneEnv, rng, B: int, T: int) -> dict:
    """True robot positions and velocities (B, T, 2), "under an obstacle" (B, T); not hidden at t = 0."""
    return _stack([list(islice(_drive(env, rng), T)) for _ in range(B)])


def lost_paths(env: DroneEnv, rng, B: int, T: int, lead: int = 50) -> dict:
    """Like ``robot_paths``, but every robot drives under an obstacle at step ``lead`` (earlier if it starts closer to one).
    With ``ClosedLoop.run(warm=...)`` the training starts when the robot has been out of sight for warm - lead steps. Chosen
    by the robot's path alone; whether the drone has lost it by then is up to the policy."""
    rows = []
    while len(rows) < B:
        it = _drive(env, rng)
        r = list(islice(it, 1))
        while not r[-1][2] and len(r) < 1200:
            r.append(next(it))
        if r[-1][2]:
            r = r[max(len(r) - 1 - lead, 0):]
            rows.append((r + list(islice(it, max(T - len(r), 0))))[:T])
    return _stack(rows)


def belief_nll(w, x, p, area: float, sd: float = 0.15, eps: float = 0.01):
    """-log[(1 - eps) sum_i w_i N(p; x_i, sd^2 I) + eps / area]  (B,); w (B, N), x (B, N, 2), p (B, 2).
    Same density as DronePF.nll_xy, mixed with ``eps`` of a uniform one (``area``: m^2 the drone can fly over).
    Without it a lost robot costs distance^2 / (2 sd^2), 2200 nat at 10 m, and a few lost episodes would decide
    everything. With it the NLL is at most -log(eps / area), 12.5 on this map: a belief that has lost the robot.
    A uniform belief over the area has log(area) = 7.9."""
    lk = -0.5 * ((x - p[:, None]) ** 2).sum(-1) / sd ** 2 - np.log(2 * np.pi * sd ** 2)
    k = torch.logsumexp(torch.log(w.clamp_min(1e-30)) + lk, 1) + np.log1p(-eps)
    return -torch.logaddexp(k, torch.full_like(k, np.log(eps / area)))


class ClosedLoop:
    """Batched drone + filter + detector as in DroneEnv. Gradients flow through the drone's dynamics.
    Images are rendered only for a policy that uses them."""

    needs_image = False

    def __init__(self, env: DroneEnv, n: int = 300, low: float = -6.0, edge: float = 0.25, device="cpu",
                 tau: float = 0.5, horizon: int = 50, kde_sd: float = 0.15):
        """tau: m, width of the sigmoid in the backward pass; horizon: the weight gradient is cut every
        ``horizon`` steps (its variance grows with the length)."""
        self.tau, self.horizon, self.kde_sd = tau, horizon, kde_sd
        self.c, self.dt, self.n, self.low, self.edge, self.m = env.cfg, env.dt, n, low, edge, MotionGuess()
        self.dev, self.env, self.area = device, env, float(np.prod(env.hi - env.lo))
        self.lo, self.hi, self.ob = (torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
                                     for a in (env.lo, env.hi, OBSTACLES))

    def _image_noise(self, g):
        self.img_rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,), device=self.dev, generator=g)))

    def _look(self, q, p):
        """Images (B, 3, H, W) in [0, 1] of the drones at q, robots at p."""
        img = np.stack([self.env.camera(a, b, self.img_rng) for a, b in zip(q.detach().cpu().numpy(), p.cpu().numpy())])
        return torch.from_numpy(img).to(self.dev).movedim(-1, -3).float() / 255

    def _start(self, p, g):
        B, z = len(p), lambda: torch.randn(len(p), self.n, device=self.dev, generator=g)
        u = lambda: torch.rand(B, self.n, device=self.dev, generator=g)
        sd = self.c.z_sd
        v, th = self.m.v_max * u(), 2 * np.pi * u()
        return torch.stack([p[:, :1] + sd * z(), p[:, 1:] + sd * z(), v * th.cos(), v * th.sin()])   # (4, B, N)

    def _predict(self, X, w, g):
        m, z = self.m, lambda: torch.randn(w.shape, device=self.dev, generator=g)
        low = 1 / (w.detach() ** 2).sum(1) < self.n / 2
        u = (torch.arange(self.n, device=self.dev) + torch.rand(len(w), 1, device=self.dev, generator=g)) / self.n
        i = torch.searchsorted(w.detach().cumsum(1), u).clamp_max(self.n - 1)
        X = torch.where(low[None, :, None], X.gather(2, i.expand(4, -1, -1)), X)
        wi = w.gather(1, i)                                         # value 1/N, gradient of the weight
        w = torch.where(low[:, None], wi / wi.detach().clamp_min(1e-30) / self.n, w)
        x, y, vx, vy = move(*X, m.v_step * z(), m.h_step * z(), self.dt, m.v_max, torch)
        return torch.stack([x + 0.01 * z(), y + 0.01 * z(), vx, vy]), w

    def _step(self, m):
        """m > 0 in the forward pass, slope of sigmoid(m / tau) in the backward pass."""
        s = torch.sigmoid(m / self.tau)
        return (m > 0).float() + s - s.detach()

    def _detector_loglik(self, X, q, p, mar, hid, g):
        """Log-likelihood (B, N) of the simulated detector, differentiable in q; detection z; distances^2 to it."""
        z = p + self.c.z_sd * torch.randn(p.shape, device=self.dev, generator=g)
        x, y, e, o = X[0], X[1], self.edge, self.ob
        d2 = (x - z[:, :1]) ** 2 + (y - z[:, 1:]) ** 2
        inside = self._step(self.c.fov / 2 - e - torch.maximum((x - q[:, :1]).abs(), (y - q[:, 1:]).abs()))
        s = (self._step(mar) * ~hid)[:, None]
        a, b = x[..., None], y[..., None]
        under = ((a > o[:, 0] - e) & (a < o[:, 2] + e) & (b > o[:, 1] - e) & (b < o[:, 3] + e)).any(-1)
        hit = (-0.5 * d2 / (self.c.z_sd ** 2 + 0.05 ** 2)).clamp_min(-30)     # limit: finite gradients
        return s * hit + (1 - s) * self.low * inside * ~under, z, d2

    def _update(self, X, w, q, p, mar, hid, g):
        lw, z, d2 = self._detector_loglik(X, q, p, mar, hid, g)
        self.seen = seen = (mar > 0) & ~hid                         # the detector's answer, given to the policy
        w = torch.softmax(torch.log(w.clamp_min(1e-30)) + lw, 1)
        new = seen & (d2.amin(1) > 0.5 ** 2)                        # detection far from all particles: restart
        return (torch.where(new[None, :, None], self._start(z, g), X),
                torch.where(new[:, None], torch.full_like(w, 1 / self.n), w))

    def run(self, policy, paths: dict, gen=None, warm: int = 0) -> dict:
        """policy: see module docstring. warm: number of first steps flown without gradient and left out of the result;
        belief, drone and memory of the policy carry on from there. Returns (B, T - warm, ...): drone; in_view, visible;
        margin: metres of the robot's centre to the border of the view (> 0: inside);
        est, est_v: belief mean of position and velocity; nll: ``belief_nll`` of the true position (nat). With gradient to the policy."""
        c, (P, U) = self.c, (paths[k].to(self.dev) for k in ("pos", "under"))
        q, dq = P[:, 0], torch.zeros_like(P[:, 0])
        sees = getattr(policy, "image", False)
        if sees:
            policy.start(len(P), gen)
            self._image_noise(gen)
        X, w = self._start(q, gen), torch.full((len(P), self.n), 1 / self.n, device=self.dev)
        out = {k: [] for k in ("drone", "margin", "cmd", "est", "est_v", "nll")}
        for t in range(P.shape[1]):
            if t:
                b = (X[:2].movedim(0, -1), X[2:].movedim(0, -1), w.detach())
                a = limit(policy(b, q, dq, self.img, self.seen) if sees else policy(b, q, dq), c.v_max)
                dq = dq + limit(a - dq, c.a_max * self.dt)
                new = torch.minimum(torch.maximum(q + dq * self.dt, self.lo), self.hi)
                dq, q = (new - q) / self.dt, new
                out["cmd"].append(a)
            mar = c.fov / 2 - (P[:, t] - q).abs().amax(-1)
            if t:
                if t % self.horizon == 0:
                    X, w = X.detach(), w.detach()
                X, w = self._predict(X, w, gen)
            if sees or self.needs_image:
                self.img = self._look(q, P[:, t])
            X, w = self._update(X, w, q, P[:, t], mar, U[:, t], gen)
            x, v = X[:2].movedim(0, -1), X[2:].movedim(0, -1)
            if t < warm:
                X, w, q, dq = (a.detach() for a in (X, w, q, dq))
                if sees:
                    policy.cut()
                out["cmd"].clear()
                continue
            for k, a in dict(drone=q, margin=mar, est=(w[..., None] * x).sum(1), est_v=(w[..., None] * v).sum(1),
                             nll=belief_nll(w, x, P[:, t], self.area, self.kde_sd)).items():
                out[k].append(a)
        out = {k: torch.stack(v, 1) for k, v in out.items()}
        iv = out["margin"] > 0
        return dict(out, in_view=iv, visible=iv & ~U[:, warm:])


class DPFLoop(ClosedLoop):
    """The actual system: drone -> rendered image -> DronePF -> belief -> policy -> drone. No simulated detector in
    the belief: every value of the forward pass comes from the images.

    A rendered image has no derivative with respect to the drone's position. The backward pass therefore
    uses the slope of the simulated detector's log-likelihood ("which particles would gain or lose weight if
    the drone saw more of this side") in place of the network's: value(DPF) + detector - stopgrad(detector).

    learn_filter: False: the DPF is frozen, its network runs without gradient. True: the losses also reach the
    observation and transition model (through the images; needs much more memory).
    ``resample`` defaults to "stopgrad": same filter as "systematic" in the forward pass, but the weights keep
    their gradient. When the robot reappears far from all particles, only the proposer of the DPF can bring them there."""

    needs_image = True

    def __init__(self, env: DroneEnv, pf: DronePF, resample="stopgrad", learn_filter: bool = False, **kw):
        super().__init__(env, n=pf.n, device=next(pf.parameters()).device, kde_sd=pf.kde_sd, **kw)
        if abs(pf.fov - env.cfg.fov) > 1e-6 or abs(pf.dt - env.dt) > 1e-6:
            raise ValueError("the filter was built for another field of view or time step")
        self.pf, self.learn = pf.requires_grad_(learn_filter), learn_filter
        pf.set_resampler(resample)

    def _geom(self, q):
        return torch.from_numpy(view_geom(q.detach().cpu().numpy(), self.c.fov, self.c.res)).to(self.dev)

    def _start(self, p, g):
        self._image_noise(g)
        return torch.stack(self.pf.start_particles(self._geom(p), g))

    def _predict(self, X, w, g):
        logw, X = self.pf.predict(torch.log(w.clamp_min(1e-30)), X.movedim(0, -1), g)
        return X.movedim(-1, 0), logw.exp()

    def _update(self, X, w, q, p, mar, hid, g):
        with torch.set_grad_enabled(self.learn and torch.is_grad_enabled()):
            F, o = self.pf.scores(self.img[:, None])
        self.seen = self.pf.sees_robot(F[:, 0], o[:, 0])
        d = self._detector_loglik(X.detach(), q, p, mar, hid, g)[0]
        logw, X, _ = self.pf.update(torch.log(w.clamp_min(1e-30)), X.movedim(0, -1), F[:, 0], o[:, 0], self._geom(q), g, d - d.detach())
        return X.movedim(-1, 0), logw.exp()


def seen_again(visible, under, within: int = 100) -> float:
    """Of the times the robot leaves an obstacle outside the view: share in which it is seen within ``within`` steps."""
    v, u = visible.cpu().numpy(), under.cpu().numpy()
    hit = [v[b, t:t + within].any() for b, t in zip(*np.nonzero(u[:, :-1] & ~u[:, 1:])) if not v[b, t + 1] and t + within < v.shape[1]]
    return float(np.mean(hit)) if hit else float("nan")


@torch.no_grad()
def sample_beliefs(env: DroneEnv, rng, gen, B: int, T: int = 300, n: int = 256, every: int = 10):
    """Beliefs (rel, vel, w) of the filter with the simulated detector, every ``every`` steps of B episodes in which the
    robot is hidden for a while; no images. For ``BeliefSummary.loss``."""
    out, k = [], count()
    def fly(b, q, dq):
        if next(k) % every == 0:
            out.append((b[0] - q[:, None], b[1], b[2]))
        return (follow_mean if len(out) % 2 else cover_mass)(b, q, dq)
    ClosedLoop(env, n).run(fly, lost_paths(env, rng, B, T), gen)
    return tuple(torch.cat(a) for a in zip(*out))


def nll_loss(r):
    """Main objective: mean NLL of the true position under the belief, over time and episodes."""
    return r["nll"].mean()


def state_metrics(r, paths, ok: float = 0.5) -> dict:
    """nll: main measure, nll_hid: while the robot is not visible. Others: errors of the belief mean; ``stable``:
    share of time with a position error below ``ok`` m. nll_se, se: standard errors of nll, err over the episodes."""
    e = (r["est"] - paths["pos"].to(r["est"].device)).norm(dim=-1)
    v = (r["est_v"] - paths["vel"].to(e.device)).norm(dim=-1)
    f = lambda x: float(x.float().mean())
    n = r["nll"]
    return dict(nll=f(n), nll_se=float(n.mean(1).std() / len(n) ** 0.5), nll_vis=f(n[r["visible"]]),
                nll_hid=f(n[~r["visible"]]), err=f(e), se=float(e.mean(1).std() / len(e) ** 0.5), p50=float(e.median()), p95=float(e.flatten().kthvalue(
        max(1, int(0.95 * e.numel()))).values), err_v=f(v), stable=f(e < ok), in_view=f(r["in_view"]), visible=f(r["visible"]),
                again=seen_again(r["visible"], paths["under"]))


def view_loss(margin, tau: float = 0.5, far: float = 0.02):
    """1 - sigmoid(margin / tau) ~ share of time outside the view. The second term grows with the distance, so
    there is a gradient also when the robot is lost; small, because alone it would favour the belief median."""
    return (torch.sigmoid(-margin / tau) + far * nn.functional.softplus(-margin / tau)).mean()


class EnvPolicy:
    """Any of the policies in DroneEnv: env.rollout(policy=EnvPolicy(policy, env)), belief = env.tracker.
    A policy with ``image`` needs rendered observations and a new EnvPolicy for every episode (memory)."""

    def __init__(self, policy, env: DroneEnv):
        self.policy, self.env, self.sees = policy, env, getattr(policy, "image", False)
        if self.sees:
            policy.eval().start(1)

    @torch.no_grad()
    def __call__(self, obs) -> np.ndarray:
        k, t = self.env.tracker, lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)[None]
        b = (t(np.stack([k.x, k.y], -1)), t(np.stack([k.vx, k.vy], -1)), t(k.w))
        img = (t(obs["image"]).movedim(-1, -3) / 255, torch.tensor([bool(obs["visible"])])) if self.sees else ()
        return self.policy(b, t(self.env.drone), t(self.env.drone_v), *img)[0].double().numpy()


__all__ = ["BeliefPolicy", "BeliefSummary", "sample_beliefs", "ClosedLoop", "DPFLoop", "EnvPolicy", "follow_mean", "cover_mass", "entropy_gain", "expected_gain", "belief_nll", "robot_paths", "lost_paths", "seen_again", "nll_loss", "state_metrics",
           "view_loss"]
