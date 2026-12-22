"""Fixed road map seen by a moving drone: partial BEV images of a robot driving on the roads.

Map (metres, x right, y up; ``NODES`` / ``EDGES`` / ``OBSTACLES``, fixed): a triangle, a square and a
square with both diagonals, 76.4 m x 32 m between the road centre lines. Roads are 1 m wide and grey,
the background is green, three yellow obstacles hang over the roads: the robot drives underneath and
is hidden there. The shortest obstacle side (12 m) is twice the side of the drone's view. The robot is a black disc, 0.5 m across: its heading cannot be seen.

Robot (``RoadDynamics``): drives exactly on the centre line. The next road is drawn when it enters a
road, so it knows where it goes: full speed on straight roads and straight across junctions, smooth
braking only before a real turn and smooth acceleration after it. Its speed level is constant within
an episode (~ N(1, 0.1^2) x v_cruise).
Drone: known position (px, py), constant height, image axes fixed to the world axes. Each frame it
photographs the square of ``fov`` metres below it. ``step(cmd)`` takes a velocity command (m/s),
followed with limited acceleration and speed. At t = 0 it is exactly above the robot's centre and
the robot is fully visible. Built-in behaviours (``cfg.policy``):
  pf       fly to the position estimated by a particle filter (drone_tracker.TrackerPF) from a
           simulated detector; the drone does not get the robot's true position, odometry,
           dynamics or route
  patrol   random waypoints all the time, independent of the robot
  escort   only for recording training images of the filter, uses the simulator's state: above the robot
           while it is visible; while it is hidden, above an imagined robot that continues from the last
           visible state with its own speed level and turns. The true robot is never followed while hidden:
           "not seen" would then always mean "under the obstacle in this image", which is false in use.

Branching (``cfg.branch``): a first-order Markov chain over directed roads. At node j, coming from
node a, the robot leaves towards b with probability P(b | a, j); no U-turns. Format (node names
``NAMES``): {"D": {"B": {"E": 0.2, "F": 0.5, "H": 0.3}, ...}, ...} = {at: {from: {to: weight}}}. Weights
are normalised; rows that are not given are uniform. The branch page of drone_simulator.html
saves such a file (``load_branch``).

The robot is visible in a frame if at least ``vis_thresh`` of it is inside the field of view and not
under an obstacle. Two separate reasons for not seeing it: ``in_view`` False, or ``occluded`` True.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from dataclasses import dataclass, field

import cv2
import numpy as np

from .drone_tracker import TrackerPF, follow_command
from .lanes import LaneConfig, RoadLanes

SCALE = 4.0                 # size of roads + obstacles: shortest obstacle side 3 * SCALE = 12 m = 2 * fov
NODES = SCALE * np.array([[0.0, 4.0],                 # 0 left tip
                  [4.2, 8.0], [4.2, 0.0],     # 1, 2 left side of the first square (top, bottom)
                  [11.9, 8.0], [11.9, 0.0],   # 3, 4 side shared by both squares
                  [19.1, 8.0], [19.1, 0.0],   # 5, 6 right side
                  [15.5, 4.0]])               # 7 crossing of the diagonals
EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 4), (3, 4), (3, 5), (4, 6), (5, 6), (3, 7), (4, 7), (5, 7), (6, 7)]
NAMES = "ABCDEFGH"
OBSTACLES = SCALE * np.array([[6.0, 6.5, 10.2, 9.5],      # xmin, ymin, xmax, ymax: top road
                      [2.3, -2.0, 6.1, 2.4],      # bottom left corner
                      [13.8, 2.0, 17.3, 6.0]])    # crossing
COLORS = dict(background=(62, 140, 62), road=(128, 128, 128), robot=(0, 0, 0), obstacle=(255, 242, 0))     # RGB


@dataclass
class DroneEnvConfig:
    road_width: float = 1.0       # m
    robot_size: float = 0.5       # m, diameter of the disc
    fov: float = 6.0              # m, side of the photographed square
    res: int = 128                # px, side of the image
    v_max: float = 2.0            # drone speed limit (m/s)
    a_max: float = 2.0            # drone acceleration limit (m/s^2)
    margin: float = 1.0           # the drone's centre stays within the road centre lines + margin (m)
    vis_thresh: float = 0.5
    noise: float = 8.0            # sd of the image noise (of 255), independent per pixel, channel and frame
    policy: str = "pf"            # pf | patrol | escort
    z_sd: float = 0.05            # m, noise of the simulated detector
    rho_sd: float = 0.1           # sd of the speed level between episodes
    branch: dict | None = None    # branch probabilities at the junctions (None: uniform)
    dynamics: LaneConfig = field(default_factory=LaneConfig)


def neighbours(j: int) -> list[int]:
    return sorted(a + b - j for a, b in EDGES if j in (a, b))


def branch_table(branch: dict | None = None) -> dict:
    """Complete normalised table {at: {from: {to: p}}} of all nodes; see the module docstring."""
    out, branch = {}, branch or {}
    ok = {NAMES[j]: [NAMES[i] for i in neighbours(j)] for j in range(len(NODES))}
    for j, rows in branch.items():
        for a, row in rows.items():
            if j not in ok or a not in ok[j] or not set(row) <= set(ok[j]) - {a}:
                raise ValueError(f"branch[{j}][{a}]: no such road in {row}")
            if min(row.values()) < 0 or not 0 < sum(row.values()) < np.inf:
                raise ValueError(f"branch[{j}][{a}]: weights must be >= 0 with a positive sum")
    for j, nb in ok.items():
        out[j] = {}
        for a in nb:
            row = branch.get(j, {}).get(a) or {b: 1.0 for b in nb if b != a}
            s = sum(row.values())
            out[j][a] = {b: float(row.get(b, 0.0)) / s for b in nb if b != a}
    return out


def load_branch(path) -> dict:
    return branch_table(json.loads(Path(path).read_text(encoding="utf-8")))


class RoadMap:
    def __init__(self, cfg: LaneConfig | None = None, branch: dict | None = None):
        self.branch = branch_table(branch)

        def weight(lane, nxt):                                    # segment lane 2k: edge k a->b, 2k+1: b->a
            if lane >= 2 * len(EDGES):
                return 1.0                                        # connector -> its only road
            _, e, n = self._kinds[nxt]
            (a, j), (_, b) = self.ends(e), self.ends(n)
            return self.branch[NAMES[j]][NAMES[a]][NAMES[b]]
        self.nodes, self.edges, self.obstacles = NODES, EDGES, OBSTACLES
        self.lanes = RoadLanes(NODES, EDGES, [NODES[list(e)] for e in EDGES], cfg or LaneConfig())
        self._kinds = self.lanes.kind
        self.lanes.pi = [np.array([weight(i, j) for j in s]) for i, s in enumerate(self.lanes.succ)]

    @staticmethod
    def ends(e: int) -> tuple[int, int]:
        """(from, to) nodes of directed road e."""
        a, b = EDGES[e // 2]
        return (b, a) if e % 2 else (a, b)

    def speed_profiles(self, c: LaneConfig) -> dict:
        """Largest speed at every sample of connector k (key k) and of the road before it (key
        (road, k)) that respects v_cruise, a_lat in the turn and braking with a_dec."""
        g, out = self.lanes, {}

        def brake(v, s):
            for i in range(len(v) - 2, -1, -1):
                v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * c.a_dec * (s[i + 1] - s[i])))
            return v

        for k in range(g.n_seg, g.n_lanes):
            e = g.kind[k][1]
            out[k] = brake(np.minimum(c.v_cruise, np.sqrt(c.a_lat / np.maximum(np.abs(g.kappa[k]), 1e-6))), g.s[k])
            v = np.full(len(g.s[e]), c.v_cruise)
            v[-1] = out[k][0]
            out[e, k] = brake(v, g.s[e])
        return out

    def road_distance(self, xy) -> np.ndarray:
        """Distance (...,) of points (..., 2) to the nearest road centre line."""
        p, a, b = np.asarray(xy, float)[..., None, :], *(NODES[[e[i] for e in EDGES]] for i in (0, 1))
        t = np.clip(((p - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)
        return np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1).min(-1)


@dataclass
class RobotState:
    lane: int                     # road (< n_seg) or connector
    s: float                      # m along the lane
    nxt: int                      # connector after the current road (= lane on a connector)
    rho: float                    # speed level of the episode
    v_ref: float                  # m/s before the speed level


class RoadDynamics:
    def __init__(self, roads: RoadMap, cfg: LaneConfig, rho_sd: float):
        self.g, self.cfg, self.rho_sd = roads.lanes, cfg, rho_sd
        self.prof = roads.speed_profiles(cfg)

    def _branch(self, road: int, rng) -> int:
        return int(self.g.succ[road][int(rng.choice(len(self.g.pi[road]), p=self.g.pi[road]))])

    def _limit(self, x: RobotState) -> float:
        key = x.lane if x.lane >= self.g.n_seg else (x.lane, x.nxt)
        return float(np.interp(x.s, self.g.s[x.lane], self.prof[key]))

    def sample_initial(self, rng) -> RobotState:
        lane = int(rng.integers(self.g.n_seg))
        x = RobotState(lane, float(rng.uniform(0, self.g.length[lane])), self._branch(lane, rng),
                       float(np.clip(rng.normal(1.0, self.rho_sd), 0.7, 1.3)), 0.0)
        x.v_ref = self._limit(x)
        return x

    def sample_next(self, x: RobotState, rng) -> RobotState:
        lane, nxt, s = x.lane, x.nxt, x.s + x.rho * x.v_ref * self.cfg.dt
        while s >= self.g.length[lane]:
            s -= self.g.length[lane]
            if lane < self.g.n_seg:
                lane = nxt
            else:
                lane = self.g.succ[lane][0]
                nxt = self._branch(lane, rng)
        n = RobotState(lane, s, nxt, x.rho, 0.0)
        n.v_ref = min(self._limit(n), x.v_ref + self.cfg.a_acc * self.cfg.dt)
        return n

    def pose(self, x: RobotState):
        return self.g.pose(x.lane, x.s)

    def speed(self, x: RobotState) -> float:
        return x.rho * x.v_ref


class DroneEnv:
    def __init__(self, cfg: DroneEnvConfig | None = None):
        self.cfg = cfg or DroneEnvConfig()
        self.map = RoadMap(self.cfg.dynamics, self.cfg.branch)
        self.dynamics = RoadDynamics(self.map, self.cfg.dynamics, self.cfg.rho_sd)
        self.dt, m = self.cfg.dynamics.dt, self.cfg.margin
        self.lo, self.hi = NODES.min(0) - m, NODES.max(0) + m
        g = (np.arange(8) + 0.5) / 8 - 0.5
        g = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        self._foot = g[np.hypot(*g.T) <= 0.5] * self.cfg.robot_size   # points on the disc

    # ---------------------------------------------------------------- simulation
    def reset(self, seed: int = 0, render: bool = True) -> dict:
        self._rng, self._rng_drone, self._rng_pf, self._rng_img = (np.random.default_rng([seed, k]) for k in range(4))
        self.robot = self.dynamics.sample_initial(self._rng)
        while True:                                               # start: robot not under an obstacle,
            pose = self.dynamics.pose(self.robot)                 # drone exactly above its centre
            self.drone, self.drone_v = np.array(pose[:2]), np.zeros(2)
            if self.visibility(pose, self.drone)[2] == 1:
                break
            self.robot = self.dynamics.sample_initial(self._rng)
        self._goal = self._rng_drone.uniform(self.lo, self.hi)
        self._ghost, self._off, self._n_off = None, np.zeros(2), 0
        self.tracker = TrackerPF(self._rng_pf, self.drone, OBSTACLES, self.cfg.fov, self.dt, z_sd=self.cfg.z_sd)
        return self._obs(render)

    def patrol(self) -> np.ndarray:
        """Velocity command towards a random waypoint, redrawn within 0.5 m of it."""
        d = self._goal - self.drone
        if np.hypot(*d) < 0.5:
            self._goal = self._rng_drone.uniform(self.lo, self.hi)
            d = self._goal - self.drone
        return d / max(np.hypot(*d), 1e-9) * min(self.cfg.v_max, np.hypot(*d))

    def pf(self) -> np.ndarray:
        return follow_command(*self.tracker.estimate(), self.drone)

    def imagine(self, rng) -> RobotState:
        """A robot that was in the last visible state and drove on until now: speed level and next turns drawn anew."""
        x = copy.copy(self._last)
        x.rho *= float(np.clip(rng.normal(1.0, 0.05), 0.85, 1.15))
        if x.lane < self.map.lanes.n_seg:
            x.nxt = self.dynamics._branch(x.lane, rng)
        for _ in range(self._n_hid):
            x = self.dynamics.sample_next(x, rng)
        return x

    def escort(self) -> np.ndarray:
        """Velocity command, see module docstring. An offset of up to 2 m per axis, redrawn every 5 s, shows the
        robot all over the image."""
        if self._n_off % 50 == 0:
            self._off = self._rng_drone.uniform(-2, 2, 2)
        self._n_off += 1
        x = self.robot
        if self._n_hid:
            self._ghost = self.imagine(self._rng_drone) if self._ghost is None else self.dynamics.sample_next(self._ghost, self._rng_drone)
            for _ in range(5):                                    # the image shows that it is not there: another one
                if self.visibility(self.dynamics.pose(self._ghost), self.drone)[2] < self.cfg.vis_thresh:
                    break
                self._ghost = self.imagine(self._rng_drone)
            x = self._ghost
        p = self.dynamics.pose(x)
        return p[:2] + self._off - self.drone + self.dynamics.speed(x) * np.array([np.cos(p[2]), np.sin(p[2])])

    def hidden_path(self, seed: int, steps: int) -> np.ndarray:
        """(steps,) robot's centre under an obstacle, for the same robot as ``rollout(seed)``."""
        self.reset(seed, render=False)
        p = [self.dynamics.pose(self.robot)[:2]]
        for _ in range(steps - 1):
            self.robot = self.dynamics.sample_next(self.robot, self._rng)
            p.append(self.dynamics.pose(self.robot)[:2])
        p = np.asarray(p)[:, None]
        return ((p > OBSTACLES[:, :2]) & (p < OBSTACLES[:, 2:])).all(-1).any(1)

    def step(self, cmd=None, render: bool = True) -> dict:
        c = self.cfg
        cmd = np.asarray(getattr(self, c.policy)() if cmd is None else cmd, float)
        cmd = cmd * min(1.0, c.v_max / max(np.hypot(*cmd), 1e-9))
        dv = cmd - self.drone_v
        self.drone_v = self.drone_v + dv * min(1.0, c.a_max * self.dt / max(np.hypot(*dv), 1e-9))
        new = np.clip(self.drone + self.drone_v * self.dt, self.lo, self.hi)
        self.drone_v, self.drone = (new - self.drone) / self.dt, new
        self.robot = self.dynamics.sample_next(self.robot, self._rng)
        self.tracker.predict()
        return self._obs(render)

    def visibility(self, pose, drone):
        """(share of the robot inside the field of view, share under an obstacle, share seen)."""
        p = self._foot + np.asarray(pose[:2])
        inside = (np.abs(p - drone) <= self.cfg.fov / 2).all(1)
        o = OBSTACLES[:, None]
        under = ((p >= o[..., :2]) & (p <= o[..., 2:])).all(-1).any(0)
        return inside.mean(), under.mean(), (inside & ~under).mean()

    def _obs(self, render):
        pose = self.dynamics.pose(self.robot)
        fov, under, seen = self.visibility(pose, self.drone)
        t = self.cfg.vis_thresh
        z = np.array(pose[:2]) + self.cfg.z_sd * self._rng_pf.standard_normal(2) if seen >= t else None
        self.tracker.update(z, self.drone)
        if seen >= t:
            self._last, self._n_hid, self._ghost = self.robot, 0, None
        else:
            self._n_hid += 1
        out = dict(pose=np.array(pose), v=self.dynamics.speed(self.robot), drone=self.drone.copy(),
                   in_view=fov >= t, occluded=under > 1 - t, visible=seen >= t,
                   est=self.tracker.estimate()[0])
        if render:
            out["image"] = self.camera(self.drone, pose, self._rng_img)
        return out

    def rollout(self, seed: int = 0, steps: int = 300, render: bool = True, policy=None) -> dict:
        """Arrays over time (T = steps). ``policy(obs) -> velocity command`` (default: cfg.policy).
        est (T, 2): position estimated by the filter that steers the drone."""
        obs = [self.reset(seed, render)]
        for _ in range(steps - 1):
            obs.append(self.step(policy(obs[-1]) if policy else None, render))
        ep = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
        return ep

    # ---------------------------------------------------------------- image
    def camera(self, center, pose, rng) -> np.ndarray:
        """Image of the drone: ``render`` plus Gaussian pixel noise."""
        img = self.render(center, pose)
        if not self.cfg.noise:
            return img
        return np.clip(np.rint(img + self.cfg.noise * rng.standard_normal(img.shape, np.float32)), 0, 255).astype(np.uint8)

    def render(self, center, pose=None, fov=None, res=None, ss: int = 4) -> np.ndarray:
        """RGB uint8 (res, res, 3) of the square of ``fov`` m around ``center``; north is up.
        fov / res may be (width, height) pairs (overview pictures). pose = None: without the robot."""
        fov = np.broadcast_to(self.cfg.fov if fov is None else fov, 2).astype(float)
        res = np.broadcast_to(self.cfg.res if res is None else res, 2).astype(int)
        k, org = res * ss / fov, np.asarray(center, float) + (-fov[0] / 2, fov[1] / 2)
        img = np.full((res[1] * ss, res[0] * ss, 3), COLORS["background"], np.uint8)

        def fill(p, color):                                       # 1/16 px precision
            q = (np.asarray(p, float) - org) * (k[0], -k[1]) - 0.5
            cv2.fillConvexPoly(img, np.round(q * 16).astype(np.int32), color, cv2.LINE_8, 4)

        r = self.cfg.road_width / 2
        for a, b in EDGES:
            t = NODES[b] - NODES[a]
            n = np.array([-t[1], t[0]]) / np.hypot(*t) * r
            fill([NODES[a] + n, NODES[b] + n, NODES[b] - n, NODES[a] - n], COLORS["road"])
        w = np.linspace(0, 2 * np.pi, 24, endpoint=False)         # round road ends at the nodes
        for p in NODES:
            fill(p + r * np.stack([np.cos(w), np.sin(w)], 1), COLORS["road"])
        if pose is not None:
            fill(pose[:2] + self.cfg.robot_size / 2 * np.stack([np.cos(w), np.sin(w)], 1), COLORS["robot"])
        for x0, y0, x1, y1 in OBSTACLES:
            fill([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], COLORS["obstacle"])
        return cv2.resize(img, (int(res[0]), int(res[1])), interpolation=cv2.INTER_AREA)


__all__ = ["DroneEnv", "DroneEnvConfig", "RoadMap", "NODES", "EDGES", "OBSTACLES", "COLORS", "NAMES",
           "branch_table", "load_branch", "neighbours"]
