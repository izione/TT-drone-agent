"""Write drone_simulator.html: the drone environment (drone_env.py) running live in the browser.

    python scripts/export_drone_html.py [--branch branch.json]
Two pages: branch probabilities of every junction (Markov chain, saved as JSON for
drone_env.load_branch / train_drone_pf.py --branch) and the observation simulator.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agv_occsim.drone_env import (COLORS, EDGES, NAMES, NODES, OBSTACLES, DroneEnv,  # noqa: E402
                                  DroneEnvConfig, load_branch)
from agv_occsim.drone_tracker import MotionGuess  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", default=None, help="initial branch probabilities (default: uniform)")
    ap.add_argument("--out", default=str(ROOT / "drone_simulator.html"))
    a = ap.parse_args()
    env = DroneEnv(DroneEnvConfig(branch=load_branch(a.branch) if a.branch else None))
    c, g, d = env.cfg, env.map.lanes, env.cfg.dynamics
    r = lambda q, n=3: np.round(q, n).tolist()
    lanes = [dict(k=list(k), x=r(q[:, 0]), y=r(q[:, 1]), h=r(h, 4), s=r(s, 4))
             for k, q, h, s in zip(g.kind, g.poly, g.heading, g.s)]
    for k in range(g.n_seg, g.n_lanes):                 # speed limits on the connector and on the road before it
        p = env.dynamics.prof
        lanes[k]["v"] = r(p[k])
        lanes[k]["u"] = r(p[g.kind[k][1], k]) if np.ptp(p[g.kind[k][1], k]) > 1e-9 else float(p[k][0])
    data = dict(names=NAMES, nodes=NODES.tolist(), edges=EDGES, obstacles=OBSTACLES.tolist(), colors=COLORS,
                lanes=lanes, branch=env.map.branch, fov=c.fov, road_width=c.road_width, robot_size=c.robot_size,
                v_max=c.v_max, a_max=c.a_max, a_acc=d.a_acc, z_sd=c.z_sd, noise=c.noise, guess=asdict(MotionGuess()), vis_thresh=c.vis_thresh, lo=env.lo.tolist(),
                hi=env.hi.tolist(), dt=d.dt, rho_sd=c.rho_sd, width=float(np.ptp(NODES[:, 0])) + 4,
                center=((NODES.min(0) + NODES.max(0)) / 2).tolist())
    html = (ROOT / "agv_occsim/web/drone_template.html").read_text(encoding="utf-8")
    html = html.replace("__RES__", str(c.res)).replace("__DATA__", json.dumps(data, separators=(",", ":")))
    Path(a.out).write_text(html, encoding="utf-8")
    print(a.out, f"{len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
