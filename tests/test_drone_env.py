import numpy as np
import pytest

from agv_occsim.drone_env import COLORS, NAMES, OBSTACLES, DroneEnv, DroneEnvConfig, branch_table, neighbours


@pytest.fixture(scope="module")
def env():
    return DroneEnv()


def test_view_is_half_of_the_shortest_obstacle_side(env):
    assert np.isclose((OBSTACLES[:, 2:] - OBSTACLES[:, :2]).min(), 2 * env.cfg.fov)


def test_robot_stays_on_the_road_and_moves_smoothly(env):
    g = env.map.lanes
    corner = env.cfg.robot_size / 2                          # radius
    assert max(env.map.road_distance(q).max() for q in g.poly) < env.cfg.road_width / 2 - corner + 0.02
    assert max(np.abs(k).max() for k in g.kappa) < 4 and min(v.min() for v in env.dynamics.prof.values()) > 0.25
    ep = env.rollout(0, 600, render=False)
    assert np.abs(np.diff(ep["v"])).max() < 0.1
    assert np.hypot(*np.diff(ep["pose"][:, :2], axis=0).T).max() < 0.16


def test_no_braking_when_going_straight():
    """Straight across junctions at constant speed, slow only in turns."""
    e = DroneEnv(DroneEnvConfig(branch={"D": {"B": {"F": 1}}}))
    g, rng = e.map.lanes, np.random.default_rng(0)
    d = e.dynamics
    road = next(k for k in range(g.n_seg) if [NAMES[i] for i in e.map.ends(k)] == ["B", "D"])
    x = d.sample_initial(rng)
    x.lane, x.s, x.nxt = road, g.length[road] - 3.0, d._branch(road, rng)
    x.v_ref, v = d._limit(x), []
    while x.lane == road or x.lane == x.nxt:
        v.append(d.speed(x))
        x = d.sample_next(x, rng)
    assert np.ptp(v) < 1e-9 and abs(v[0] - x.rho * e.cfg.dynamics.v_cruise) < 1e-9 and len(v) > 20
    ep = e.rollout(0, 900, render=False)
    w = np.abs(np.diff(np.unwrap(ep["pose"][:, 2]))) / e.dt
    assert ep["v"].min() < 0.6 * ep["v"].max() and ep["v"][1:][w > 0.6].max() < 0.95 * ep["v"].max()


def test_drone_follows_the_filter(env):
    """The drone stays at the estimate, which is exact while the robot is visible. It may lose the robot
    after an obstacle: it does not know how the robot moves."""
    err = []
    for s in range(6):
        ep = env.rollout(s, 400, render=False)
        err.append(np.hypot(*(ep["est"] - ep["pose"][:, :2]).T)[ep["visible"]])
        assert np.hypot(*(ep["est"] - ep["drone"]).T)[20:].mean() < 1.0
    assert np.mean(np.concatenate(err)) < 0.15


def test_flags_and_drone_limits(env):
    ep = env.rollout(1, 600, render=False)
    x, y = ep["pose"][:, :2].T
    under = np.any([(x > a) & (x < c) & (y > b) & (y < d) for a, b, c, d in OBSTACLES], 0)
    assert (under == ep["occluded"]).mean() > 0.98 and ep["visible"][0]
    assert all(np.allclose(o["drone"], o["pose"][:2]) for o in (env.reset(s, render=False) for s in range(20)))
    assert not (ep["visible"] & ~ep["in_view"]).any() and not (ep["visible"] & ep["occluded"]).any()
    assert np.hypot(*np.diff(ep["drone"], axis=0).T).max() <= env.cfg.v_max * env.dt + 1e-9
    assert "odom" not in ep                                  # the drone is not told how the robot moves


def test_image_shows_the_robot_only_when_visible(env):
    seed = next(s for s in range(50) if 50 < (~env.rollout(s, 300, render=False)["visible"]).sum() < 250)
    ep = env.rollout(seed, 300)
    assert ep["image"].shape == (300, 128, 128, 3)
    black = (ep["image"].max(-1) < 60).sum((1, 2))
    px = np.pi / 4 * (env.cfg.robot_size / env.cfg.fov * env.cfg.res) ** 2
    hidden = np.array([env.visibility(p, d)[2] == 0 for p, d in zip(ep["pose"], ep["drone"])])
    full = np.array([env.visibility(p, d)[2] == 1 for p, d in zip(ep["pose"], ep["drone"])])
    assert hidden.any() and full.any()
    assert (black[hidden] == 0).all() and (np.abs(black[full] - px) < 0.35 * px).all()
    t = int(np.flatnonzero(full)[0])                                    # at the projected position
    u, v = (ep["pose"][t, :2] - ep["drone"][t]) * (1, -1) / env.cfg.fov * 128 + 64
    assert ep["image"][t, int(v), int(u)].max() < 30
    turned = env.render(ep["drone"][t], ep["pose"][t] + (0, 0, 1.0))      # the heading is not visible
    clean = env.render(ep["drone"][t], ep["pose"][t]).astype(float)         # weak noise, new in every frame
    d = ep["image"][t] - clean
    assert (turned == clean).all()
    assert 0.6 * env.cfg.noise < d.std() < 1.1 * env.cfg.noise
    assert set(COLORS) == {"background", "road", "robot", "obstacle"}


def test_drone_command_and_determinism(env):
    env.reset(5, render=False)
    a = env.drone.copy()
    for _ in range(20):
        o = env.step((0.0, 0.0), render=False)
    assert np.allclose(o["drone"], a)
    e1, e2 = env.rollout(7, 50, render=False), DroneEnv(DroneEnvConfig()).rollout(7, 50, render=False)
    assert all(np.array_equal(e1[k], e2[k]) for k in e1)


def test_branch_probabilities():
    """The robot leaves junction D (coming from B) with the configured probabilities."""
    want = {"E": 1.0, "F": 6.0, "H": 3.0}
    e = DroneEnv(DroneEnvConfig(branch={"D": {"B": want}}))
    g, road = e.map.lanes, {}
    for k in range(g.n_seg):
        a, b = e.map.ends(k)
        road[NAMES[a] + NAMES[b]] = k
        assert abs(g.pi[k].sum() - 1) < 1e-12 and len(g.pi[k]) == len(neighbours(b)) - 1
    rng, n, hit = np.random.default_rng(0), 4000, dict.fromkeys(want, 0)
    for _ in range(n):
        lane = e.dynamics._branch(road["BD"], rng)
        hit[NAMES[e.map.ends(g.kind[lane][2])[1]]] += 1
    assert all(abs(hit[b] / n - w / 10) < 0.03 for b, w in want.items())
    assert np.allclose(g.pi[road["AB"]], 0.5)                             # rows not given: uniform
    for bad in ({"D": {"A": {"E": 1}}}, {"D": {"B": {"B": 1}}}, {"D": {"B": {"E": 0}}}):
        with pytest.raises(ValueError):
            branch_table(bad)
