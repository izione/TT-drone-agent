"""Lanes of the road map: directed roads and smooth turns between them (drone_env.py drives on them).

    segment lane   every road in both directions, cut off before the junctions
    connector      turn from the end of one road to the start of another at a junction, no U-turns
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LaneConfig:
    """Speed limits of the robot and shape of the turns."""
    dt: float = 0.1               # s per step (camera rate 10 Hz)
    v_cruise: float = 1.1         # m/s
    a_lat: float = 0.35           # lateral acceleration limit in turns (m/s^2)
    a_acc: float = 0.3            # acceleration (m/s^2)
    a_dec: float = 0.3            # braking (m/s^2)
    trim: float = 1.0             # a turn starts this far before its junction (m)
    trim_frac: float = 0.5        # ... at most this share of the shortest road of the junction
    ds: float = 0.05              # sampling of the lanes (m)


def resample(poly: np.ndarray, step: float = 0.05) -> np.ndarray:
    """Polyline resampled uniformly in arc length."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(t, s, poly[:, 0]), np.interp(t, s, poly[:, 1])], 1)


def arc_param(q: np.ndarray, smooth: float = 0.3):
    """Arc length and signed curvature (heading change per metre, averaged over `smooth` m)."""
    seg = np.linalg.norm(np.diff(q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    h = np.unwrap(np.arctan2(*np.diff(q, axis=0).T[::-1]))
    sm = 0.5 * (s[1:] + s[:-1])
    k = np.interp(s, 0.5 * (sm[1:] + sm[:-1]), np.diff(h) / np.maximum(np.diff(sm), 1e-9))
    if smooth and len(k) > 3:
        w = max(1, int(round(smooth / max(np.median(seg), 1e-6))))
        k = np.convolve(np.pad(k, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), "same")[w:-w]
    return s, k


class RoadLanes:
    """Lanes (polylines every ds metres) with successors and branch probabilities (``pi``; uniform here,
    set by drone_env.RoadMap)."""

    def __init__(self, junctions, edges, polys, c: LaneConfig):
        ds = c.ds
        tape, frm, to = [], [], []                # directed tape edges: 2k = a->b, 2k+1 = b->a
        for (a, b), p in zip(edges, polys):
            for u, v, q in ((a, b, p), (b, a, p[::-1])):
                tape.append(resample(q, ds))
                frm.append(u)
                to.append(v)
        tape_s, tape_k = zip(*(arc_param(q) for q in tape))
        L = np.array([s[-1] for s in tape_s])
        out = {}
        for e, u in enumerate(frm):
            out.setdefault(u, []).append(e)
        trim = {j: min(c.trim, c.trim_frac * min(L[e] for e in es)) for j, es in out.items()}

        def at(e, s):
            q, ss = tape[e], tape_s[e]
            p = np.array([np.interp(s, ss, q[:, 0]), np.interp(s, ss, q[:, 1])])
            a = np.array([np.interp(s - 0.05, ss, q[:, 0]), np.interp(s - 0.05, ss, q[:, 1])])
            b = np.array([np.interp(s + 0.05, ss, q[:, 0]), np.interp(s + 0.05, ss, q[:, 1])])
            return p, (b - a) / np.linalg.norm(b - a), np.interp(s, ss, tape_k[e])

        self.poly, self.kind, self.succ = [], [], []
        seg_id = {}
        for e in range(len(tape)):                # segment lanes
            s0, s1 = trim[frm[e]], L[e] - trim[to[e]]
            ss = np.arange(s0, s1 - 1e-6, ds)         # no duplicate of the end point added below
            q = np.stack([np.interp(ss, tape_s[e], tape[e][:, 0]), np.interp(ss, tape_s[e], tape[e][:, 1])], 1)
            seg_id[e] = len(self.poly)
            self.poly.append(np.vstack([q, at(e, s1)[0]]))
            self.kind.append(("seg", e))
            self.succ.append([])
        for e in range(len(tape)):                # connectors
            for n in out[to[e]]:
                if n == e ^ 1:
                    continue
                d = trim[to[e]]
                A, tA, kA = at(e, L[e] - d)
                B, tB, kB = at(n, d)
                cid = len(self.poly)
                self.poly.append(resample(self.connect(A, tA, kA, B, tB, kB), ds))
                self.kind.append(("conn", e, n))
                self.succ.append([seg_id[n]])
                self.succ[seg_id[e]].append(cid)
        n_l = len(self.poly)
        self.pi = [np.full(len(j), 1 / len(j)) for j in self.succ]
        self.s, self.kappa = (list(t) for t in zip(*(arc_param(q) for q in self.poly)))
        self.heading = [np.unwrap(np.arctan2(*np.gradient(q, axis=0).T[::-1])) for q in self.poly]
        self.length = np.array([s[-1] for s in self.s])
        self.n_seg = len(tape)
        self.n_lanes = n_l

    def connect(self, A, tA, kA, B, tB, kB):
        """Turn with the curvature profile sin^2: 0 at both ends, so the turn rate is smooth."""
        turn = np.arctan2(tA[0] * tB[1] - tA[1] * tB[0], tA @ tB)
        s = np.linspace(0, 1, 201)
        th = turn * (s - np.sin(2 * np.pi * s) / (2 * np.pi))
        d = np.stack([np.cos(th), np.sin(th)], 1)
        q = np.vstack([[0, 0], np.cumsum((d[1:] + d[:-1]) / 2, 0)])
        u, w = q[-1], B - A                                       # rotate and scale the end point onto B
        c, si = (u @ w) / (u @ u), (u[0] * w[1] - u[1] * w[0]) / (u @ u)
        return A + q @ np.array([[c, si], [-si, c]])

    def pose(self, lane: int, s: float):
        q, ss = self.poly[lane], self.s[lane]
        return (float(np.interp(s, ss, q[:, 0])), float(np.interp(s, ss, q[:, 1])),
                float(np.interp(s, ss, self.heading[lane])))


__all__ = ["LaneConfig", "RoadLanes"]
