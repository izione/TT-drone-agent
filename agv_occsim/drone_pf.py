"""Differentiable particle filter on the partial views of the drone (drone_env.py).

Inputs are the images and the drone's own position. The robot's odometry, dynamics and route and the road
map are not given. Particle state z = (x, y, vx, vy): position and velocity; the loss
and all measures look at the position.

  start        at t = 0 the drone is above the robot's centre: position ~ N(q_0, start_sd^2),
               velocity in any direction with speed ~ U(0, INIT_V_MAX)
  t >= 1       resampling (resampling.py), transition (transition.VelocityTransition, learned) plus small
               jitter, log-weights += temp * score(image_t, particle) with a learned temperature
  coordinates  the image shows the square of ``fov`` m below the known drone position q_t, so the
               pixel <-> world mapping changes every frame (``view_geom``). q_t is used for nothing
               else: neither network receives q_t or any world position, so the single fixed map
               cannot be stored as "positions where the robot can be".
  outside      particles outside the view share one score o_t per image, "the robot is not in this
               image" (second output of ObsNet)

  dead zone    (``dead`` > 0) an image that does not show the robot says nothing about "under this obstacle" against
               "outside the view", but the learned scores differ a little, and the weights add the difference up over every
               hidden step: particles outside the view (or in a part of the obstacle) die without evidence, and a drone that
               follows the estimate confirms it. Scores within ``dead`` nats of o_t count as o_t, larger differences shrink by
               ``dead``. Real evidence (robot seen, empty ground seen) is many nats.

  proposer     (``propose`` > 0) particles only move with the transition: if none is near the robot when it is seen again,
               no weight can repair the belief. Hypothesis "the belief is wrong", prior probability eps per step
               (learned), under which the robot is anywhere on ``AREA`` m^2. Given the image, the part of it that lies in the view has
               the share
                   rho = eps L_new / ((1 - eps) L_old + eps L_new)
                   L_old = sum_i w_i exp(score_i),    L_new = sum_cells exp(score) cell / AREA
               robot seen, particles near:  L_old large        -> rho ~ 0
               robot seen, none near:       L_old ~ 0          -> rho large; ~ 1 if the scores are sharp, else a few per
                                                                   cent, which the next image confirms (weights)
               robot not seen:              no peak, L_new ~ 0 -> rho ~ 0
               ``propose`` extra particles are drawn from the score map (velocity: any, one image does not show it) and
               share the weight rho, the old ones 1 - rho. They are always drawn; only the weight decides, so rho and
               with it eps and the scores get a gradient. The next resampling goes back to n particles.

Training loss (``dpf_loss``): -log sum_i w_i N(xy_true; xy_i, kde_sd^2 I), the posterior NLL of the true
position, averaged over steps, steps with a hidden robot up-weighted, plus aux x the single-frame loss.

Single-frame loss: F and o_t are trained as log likelihood ratios under a reference prior that is
uniform over the view (density 1 per m^2) and gives the outside the mass of an area ``A_OUT``:
    in view:  -log p = log Z - F(p*)     outside:  log Z - o_t - log(A_OUT)
    Z = sum_cells exp(F) cell + exp(o_t) A_OUT

Curriculum (``curriculum``, ``unseen_steps``, ``until_lost``): after 18 s without an image the particles of an
untrained filter are far from the robot and the gradient says little. Training of the transition therefore starts
with short times: a sequence counts up to the step at which the robot has been unseen for longer than a limit
(what follows depends on a belief that had no chance to be right), and the kernel of the NLL starts wide.
Evaluation always uses all steps and ``kde_sd``.

``random_frames`` draws its poses from exactly this prior (also off the roads).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .drone_env import DroneEnv
from .obs_model import ObsNet, score
from .resampling import make_resampler
from .transition import VelocityTransition

P_OUT = 0.25                                   # share of random_frames without the robot in view
AREA = 2500.0                                 # m^2, rough size of the region the robot can be in; only eps / AREA matters
INIT_V_MAX = 1.5                               # m/s, largest speed in the first frame


def view_geom(drone: np.ndarray, fov: float, res: int) -> np.ndarray:
    """(..., 4) = x0, y1, px per m in x and y, of the image taken at drone positions (..., 2)."""
    q = np.asarray(drone, np.float32)
    k = np.full(q.shape[:-1], res / fov, np.float32)
    return np.stack([q[..., 0] - fov / 2, q[..., 1] + fov / 2, k, k], -1).astype(np.float32)


def world_to_px(geom, x, y):
    """geom (B, 4) = x0, y1, px per m in x and y; x, y (B, N) -> pixel coords u, v (B, N)."""
    return (x - geom[:, :1]) * geom[:, 2:3], (geom[:, 1:2] - y) * geom[:, 3:4]


class DronePF(nn.Module):
    """``resample``: a name in resampling.RESAMPLERS or a callable (logw, X, gen) -> (logw, X) with X
    (B, N, 4). ``alpha`` is for "soft", ``ot_eps`` for "ot"."""

    def __init__(self, net: nn.Module, fov: float = 6.0, start_sd: float = 0.05, dt: float = 0.1,
                 n_particles: int = 256, resample="systematic", transition: nn.Module | None = None,
                 alpha: float = 0.5, ot_eps: float = 0.02, temp: float = 1.0, kde_sd: float = 0.15,
                 jitter: float = 0.005, propose: int = 0, eps: float = 0.01, dead: float = 0.0):
        super().__init__()
        self.net, self.fov, self.start_sd, self.dt, self.n = net, fov, start_sd, dt, n_particles
        self.alpha, self.ot_eps, self.kde_sd, self.jitter = alpha, ot_eps, kde_sd, jitter
        self.trans = transition or VelocityTransition()
        self.set_resampler(resample)
        self.log_temp = nn.Parameter(torch.tensor(math.log(temp)))
        self.dead = dead
        self.propose, self.logit_eps = propose, nn.Parameter(torch.tensor(math.log(eps / (1 - eps))))

    @property
    def temp(self):
        return self.log_temp.exp()

    def set_resampler(self, resample):
        if not callable(resample):
            kw = {}
            if resample == "soft":
                kw = dict(alpha=self.alpha)
            elif resample == "ot":            # velocities count as the motion of one step
                kw = dict(eps=self.ot_eps, angle_dims=(), lengths=(1.0, 1.0, self.dt, self.dt))
            resample = make_resampler(resample, **kw)
        self.resample = resample

    # ------------------------------------------------------------------ pieces
    def scores(self, images, chunk: int = 0):
        """images (B, T, 3, H, W) in [0, 1] -> F (B, T, H, W), outside (B, T). chunk > 0: with gradient, the network runs on
        ``chunk`` images at a time and once more in the backward pass instead of storing its activations (about
        14 MB per 64 px image at width 32): same result, less memory, about a third more time in the network."""
        B, T = images.shape[:2]
        x = images.flatten(0, 1)
        if chunk and torch.is_grad_enabled():
            F, o = (torch.cat(a) for a in zip(*(checkpoint(self.net, c, use_reentrant=False) for c in x.split(chunk))))
        else:
            F, o = self.net(x)
        return F.float().unflatten(0, (B, T)), o.float().unflatten(0, (B, T))

    @torch.no_grad()
    def sees_robot(self, F, outside, size: float = 0.6, p: float = 0.5):
        """Does the image show the robot, judged by the scores alone (B,) bool: is more than ``p`` of the single-frame
        posterior (view and outside, prior of the training) within one square of ``size`` m? A robot that is
        under an obstacle or elsewhere leaves it spread out. F (B, H, W), outside (B,)."""
        H, W = F.shape[-2:]
        log_out = outside + math.log(self.fov ** 2 * P_OUT / (1 - P_OUT)) - math.log(self.fov ** 2 / (H * W))
        P = torch.softmax(torch.cat([F.flatten(1), log_out[:, None]], 1), 1)[:, :-1].view(-1, 1, H, W)
        k = 2 * round(size / self.fov * W / 2) + 1
        return nn.functional.avg_pool2d(P, k, 1, k // 2, count_include_pad=True).amax((1, 2, 3)) * k * k > p

    def start_particles(self, geom0, gen=None):
        B, dev = len(geom0), geom0.device
        z = lambda: torch.randn(B, self.n, device=dev, generator=gen)
        q = geom0[:, :2] + self.fov / 2 * torch.tensor([1.0, -1.0], device=dev)
        th = 2 * math.pi * torch.rand(B, self.n, device=dev, generator=gen) - math.pi
        v = INIT_V_MAX * torch.rand(B, self.n, device=dev, generator=gen)
        return q[:, :1] + self.start_sd * z(), q[:, 1:] + self.start_sd * z(), v * th.cos(), v * th.sin()

    def loglik(self, F, outside, geom, x, y):
        """temp * score of the particles (B, N) in one frame: F (B, H, W), outside (B,), geom (B, 4)."""
        u, v = world_to_px(geom, x, y)
        H, W = F.shape[-2:]
        s = score(F, torch.stack([u, v], -1))
        s = torch.where((u >= 0) & (u <= W) & (v >= 0) & (v <= H), s, outside[:, None].expand_as(s))
        return self.temp * s

    def predict(self, logw, X, gen=None):
        """Resampling and transition: logw (B, N), X (B, N, 4) -> the same for the next step."""
        if X.shape[1] > self.n and getattr(self.resample, "sizes", False):
            logw, X = self.resample(logw, X, gen, self.n)             # n directly: drawing twice would copy particles in every step
        else:
            logw, X = self.resample(logw, X, gen)
        if X.shape[1] > self.n:                                       # ot, own resamplers: evenly spaced n of the result
            m = X.shape[1]
            i = ((torch.arange(self.n, device=X.device) + torch.rand(len(X), 1, device=X.device, generator=gen)) * m / self.n).long().clamp_max(m - 1)
            logw, X = torch.log_softmax(logw.gather(1, i), 1), X.gather(1, i[..., None].expand(-1, -1, X.shape[-1]))
        z = lambda: torch.randn(X.shape[:2], device=X.device, generator=gen)
        x, y, vx, vy = self.trans(*X.unbind(-1), self.dt, z(), z())
        return logw, torch.stack([x + self.jitter * z(), y + self.jitter * z(), vx, vy], -1)

    def update(self, logw, X, F, outside, geom, gen=None, extra=0.0):
        """Weights of the particles after one image, and the proposed particles if there are any. logw (B, N), X (B, N, 4),
        F (B, H, W), outside (B,), geom (B, 4), extra: added to the log-likelihood. Returns logw, X, rho (B,)."""
        if self.dead:
            F = outside[:, None, None] + nn.functional.softshrink(F - outside[:, None, None], self.dead)
        lw = logw + self.loglik(F, outside, geom, *X[..., :2].unbind(-1)) + extra
        old = torch.logsumexp(lw, 1)
        if not self.propose:
            return lw - old[:, None], X, torch.zeros_like(old)
        (B, H, W), M, dev = F.shape, self.propose, F.device
        s = self.temp * F.flatten(1)
        new = torch.logsumexp(s, 1) + math.log(self.fov ** 2 / (H * W) / AREA) + nn.functional.logsigmoid(self.logit_eps)
        old_ = old + nn.functional.logsigmoid(-self.logit_eps)
        both = torch.logaddexp(old_, new)
        lp = torch.log_softmax(s, 1)
        c = torch.multinomial(lp.detach().exp(), M, True, generator=gen)
        u = lambda: torch.rand(B, M, device=dev, generator=gen)
        x, y = geom[:, :1] + (c % W + u()) / geom[:, 2:3], geom[:, 1:2] - (c // W + u()) / geom[:, 3:4]
        v, th = INIT_V_MAX * u(), 2 * math.pi * u()
        lc = lp.gather(1, c)                                          # value 1 / M each, gradient of the density they are drawn from
        add = (new - both)[:, None] - math.log(M) + lc - lc.detach()
        return (torch.cat([lw - old[:, None] + (old_ - both)[:, None], add], 1),
                torch.cat([X, torch.stack([x, y, v * th.cos(), v * th.sin()], -1)], 1), (new - both).exp())

    def nll_xy(self, logw, x, y, xy_true, sd: float | None = None):
        """-log sum_i w_i N(xy_true; (x_i, y_i), sd^2 I)  (B,); sd: default kde_sd."""
        sd = sd or self.kde_sd
        d2 = (x - xy_true[:, :1]) ** 2 + (y - xy_true[:, 1:2]) ** 2
        lk = -0.5 * d2 / sd ** 2 - math.log(2 * math.pi * sd ** 2)
        return -torch.logsumexp(logw + lk, 1)

    # ------------------------------------------------------------------ unrolled filter
    def forward(self, images, geom, pose, gen=None, F=None, outside=None, kde_sd: float | None = None):
        """images (B, T, 3, H, W) in [0, 1] (or F, outside = scores(images)), geom (B, T, 4), pose (B, T, >= 2)
        true positions (for the loss only); kde_sd: kernel of the NLL, default self.kde_sd. Returns nll (B, T), mean_xy (B, T, 2), err (B, T), rho (B, T), F, outside."""
        if F is None:
            F, outside = self.scores(images)
        X = torch.stack(self.start_particles(geom[:, 0], gen), -1)
        logw, nll, mean_xy, rho = torch.full(X.shape[:2], -math.log(self.n), device=X.device), [], [], []
        for t in range(F.shape[1]):
            if t:
                logw, X = self.predict(logw, X, gen)
            logw, X, r = self.update(logw, X, F[:, t], outside[:, t], geom[:, t], gen)
            rho.append(r.detach())
            nll.append(self.nll_xy(logw, X[..., 0], X[..., 1], pose[:, t, :2], kde_sd))
            mean_xy.append((logw.exp()[..., None] * X[..., :2]).sum(1))
        nll, mean_xy = torch.stack(nll, 1), torch.stack(mean_xy, 1)
        return dict(nll=nll, mean_xy=mean_xy, err=(mean_xy.detach() - pose[..., :2]).norm(dim=-1), rho=torch.stack(rho, 1), F=F, outside=outside)

    def frame_loss(self, F, outside, geom, pose):
        """Single-frame loss (nats) of every frame, (B, T)."""
        return obs_loss_drone(F.flatten(0, 1), outside.flatten(), geom.flatten(0, 1),
                              pose.flatten(0, 1), self.fov).unflatten(0, F.shape[:2])


def unseen_steps(hidden):
    """hidden (B, T) bool -> (B, T) number of steps since the robot was last visible, 0 while it is."""
    t = torch.arange(1, hidden.shape[1] + 1, device=hidden.device).expand(hidden.shape)
    return t - torch.where(hidden, 0, t).cummax(1).values


def until_lost(hidden, limit: int):
    """(B, T) bool: steps before the robot has been unseen for more than ``limit`` steps for the first time; 0: all."""
    return (unseen_steps(hidden) <= limit).cummin(1).values if limit else torch.ones_like(hidden)


def curriculum(step: int, steps: int, limits, sd0: float, sd1: float):
    """step 1..steps, divided into len(limits) equal parts -> (limit of the part, kernel sd). The sd goes
    geometrically from sd0 in the first part to sd1 in the last."""
    k = min((step - 1) * len(limits) // max(steps, 1), len(limits) - 1)
    return limits[k], sd1 if k == len(limits) - 1 else sd0 * (sd1 / sd0) ** (k / (len(limits) - 1))


def dpf_loss(out, hidden, hid_weight: float = 1.0, frame=None, aux: float = 0.0, use=None):
    """Scalar training loss: weighted mean posterior NLL (+ aux x single-frame loss); use (B, T) bool: steps that count."""
    wt = 1.0 + (hid_weight - 1.0) * hidden.float()
    if use is not None:
        wt = wt * use
    loss = (out["nll"] * wt).sum() / wt.sum()
    if frame is not None and aux:
        loss = loss + aux * frame.mean()
    return loss


def save_drone_pf(path, pf: DronePF, net_args: dict, res: int, **extra):
    """Everything ``load_drone_pf`` needs; res: image size the network was trained with."""
    torch.save(dict(extra, state_dict=pf.state_dict(), net_args=net_args, res=res, fov=pf.fov, dt=pf.dt,
                    n_particles=pf.n, propose=pf.propose, dead=pf.dead), path)


def load_drone_pf(path, device="cpu", **kw):
    """Returns (DronePF in eval mode, res). kw replaces constructor arguments (n_particles, resample, propose, dead)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    pf = DronePF(ObsNet(**ck["net_args"]), **{**{k: ck[k] for k in ("fov", "dt", "n_particles", "propose", "dead") if k in ck}, **kw})
    pf.load_state_dict(ck["state_dict"])
    return pf.to(device).eval(), ck["res"]


def obs_loss_drone(F, outside, geom, pose, fov: float):
    """F (M, H, W), outside (M,), geom (M, 4), pose (M, >= 2): x, y first -> (M,), see module docstring."""
    H, W = F.shape[1:]
    u, v = (a[:, 0] for a in world_to_px(geom, pose[:, :1], pose[:, 1:2]))
    log_cell = math.log(fov ** 2 / (H * W))
    o = outside + math.log(fov ** 2 * P_OUT / (1 - P_OUT))
    log_z = torch.logaddexp(torch.logsumexp(F.flatten(1), 1) + log_cell, o)
    f = score(F, torch.stack([u, v], -1)[:, None])[:, 0]
    inside = (u >= 0) & (u <= W) & (v >= 0) & (v <= H)
    return log_z - torch.where(inside, f, o)


# ---------------------------------------------------------------- data (numpy)
def random_frames(env: DroneEnv, rng, n: int) -> dict:
    """Independent frames for the single-frame loss: drone anywhere over the map, robot uniform in
    the view (with prob. P_OUT the robot is elsewhere, i.e. not in the image)."""
    f, imgs, qs, poses = env.cfg.fov, [], [], []
    for _ in range(n):
        q = rng.uniform(env.lo, env.hi)
        p = q + rng.uniform(-0.5, 0.5, 2) * f
        if rng.random() < P_OUT:
            while np.abs(p - q).max() <= f / 2:
                p = q + rng.uniform(-1.0, 1.0, 2) * f
        imgs.append(env.camera(q, p, rng)), qs.append(q), poses.append(p)
    return dict(images=np.stack(imgs), geom=view_geom(np.stack(qs), f, env.cfg.res),
                pose=np.stack(poses).astype(np.float32))


def make_sequence(env: DroneEnv, rng, T: int = 300, p_hid: float = 0.8, render: bool = True) -> dict:
    """First T frames of an episode, drone above the robot at t = 0, then flown by ``DroneEnv.escort``. With
    probability p_hid one in which the robot drives under an obstacle and out again at least 2 s before the end
    (if found in 100 tries). Chosen by the robot's path alone: choosing episodes in which the drone sees
    it again would tell the filter that the robot is where the drone waits."""
    want = rng.random() < p_hid
    for _ in range(100):
        seed = int(rng.integers(2 ** 31))
        if not want:
            break
        u = env.hidden_path(seed, max(T - 20, 2))
        if (u[:-1] & ~u[1:]).any():
            break
    ep = env.rollout(seed, T, render=False, policy=lambda obs: env.escort())
    imgs = np.stack([env.camera(q, p, rng) for q, p in zip(ep["drone"], ep["pose"])]) if render else None
    out = dict(pose=ep["pose"].astype(np.float32), hidden=~ep["visible"],
               occluded=ep["occluded"], in_view=ep["in_view"], geom=view_geom(ep["drone"], env.cfg.fov, env.cfg.res))
    return dict(out, images=imgs) if render else out


__all__ = ["DronePF", "dpf_loss", "unseen_steps", "until_lost", "curriculum", "save_drone_pf", "load_drone_pf", "obs_loss_drone", "random_frames", "make_sequence", "view_geom", "world_to_px", "P_OUT"]
