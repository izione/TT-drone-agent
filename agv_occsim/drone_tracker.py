"""Particle filter that steers the drone (drone_env.py, policy "pf"): the drone flies to the filter's
estimate, never to the true position.

The drone knows neither the robot's odometry nor its dynamics, roads or route. Particle state
(x, y, vx, vy); the motion assumption is generic, not the simulator's model: speed and direction of the
velocity change slowly (``MotionGuess``), so the belief spreads while the robot is hidden.
Observation: a simulated detector, standing in for the learned image model (drone_pf.OnlineDronePF
uses that one instead):
  robot visible      z = position + N(0, z_sd^2)
  robot not visible  particles that should be seen become unlikely (factor e^low): those inside the
                     view and not under an obstacle, with ``edge`` metres of tolerance. Obstacles are
                     used only inside the view, where the drone's image shows them.
Start: the drone is above the robot; velocity unknown. If a detection is far from
all particles the filter restarts there (``n_reloc``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MotionGuess:
    v_max: float = 1.5            # m/s, start: speed ~ U(0, v_max), any direction; speed reflected at 0 and v_max
    v_step: float = 0.05          # sd of the speed change per step of 0.1 s (m/s)
    h_step: float = 0.1           # sd of the change of direction per step (rad)


def move(x, y, vx, vy, dv, dh, dt, v_max=None, xp=np):
    """One step: the speed changes by dv (reflected at 0 and, if given, at v_max), the direction by dh (rad); the
    position moves with the new velocity. xp: numpy or torch. Returns x, y, vx, vy."""
    s = xp.sqrt(vx * vx + vy * vy + 1e-12)
    n = abs(s + dv)
    if v_max is not None:
        n = xp.where(n > v_max, 2 * v_max - n, n)
    c, d, k = xp.cos(dh), xp.sin(dh), n / s
    vx, vy = k * (c * vx - d * vy), k * (d * vx + c * vy)
    return x + vx * dt, y + vy * dt, vx, vy


def follow_command(est, vel, drone, gain: float = 1.0) -> np.ndarray:
    """Velocity command towards the estimated position, plus the estimated robot velocity."""
    return gain * (np.asarray(est) - drone) + vel


class TrackerPF:
    def __init__(self, rng, start, obstacles, fov: float, dt: float, n: int = 600, z_sd: float = 0.05,
                 low: float = -6.0, edge: float = 0.25, motion: MotionGuess | None = None):
        self.rng, self.obst, self.fov, self.dt, self.m = rng, np.asarray(obstacles), fov, dt, motion or MotionGuess()
        self.n, self.z_sd, self.low, self.edge, self.n_reloc = n, z_sd, low, edge, 0
        self._init(start)

    def _init(self, p):
        r, n = self.rng, self.n
        self.x, self.y = (c + self.z_sd * r.standard_normal(n) for c in p)
        v, th = r.uniform(0, self.m.v_max, n), r.uniform(-np.pi, np.pi, n)
        self.vx, self.vy = v * np.cos(th), v * np.sin(th)
        self.w = np.full(n, 1 / n)

    def predict(self):
        r, n, m = self.rng, self.n, self.m
        if 1 / (self.w ** 2).sum() < n / 2:
            i = np.searchsorted(np.cumsum(self.w), (np.arange(n) + r.random()) / n).clip(0, n - 1)
            self.x, self.y, self.vx, self.vy = (a[i] for a in (self.x, self.y, self.vx, self.vy))
            self.w = np.full(n, 1 / n)
        self.x, self.y, self.vx, self.vy = move(self.x, self.y, self.vx, self.vy, m.v_step * r.standard_normal(n),
                                                m.h_step * r.standard_normal(n), self.dt, m.v_max)
        self.x, self.y = (a + 0.01 * r.standard_normal(n) for a in (self.x, self.y))

    def update(self, z, drone):
        """z: detection (x, y) or None; drone: its position."""
        if z is not None:
            d2 = (self.x - z[0]) ** 2 + (self.y - z[1]) ** 2
            if d2.min() > 0.5 ** 2:
                self._init(z)
                self.n_reloc += 1
                return
            lw = -0.5 * d2 / (self.z_sd ** 2 + 0.05 ** 2)
        else:
            e, o = self.edge, self.obst[:, :, None]
            inside = np.maximum(abs(self.x - drone[0]), abs(self.y - drone[1])) < self.fov / 2 - e
            under = ((self.x > o[:, 0] - e) & (self.x < o[:, 2] + e) & (self.y > o[:, 1] - e) & (self.y < o[:, 3] + e)).any(0)
            lw = np.where(inside & ~under, self.low, 0.0)
        w = self.w * np.exp(lw - lw.max())
        self.w = w / w.sum()

    def estimate(self):
        """Weighted mean position and velocity vector."""
        return (np.array([self.w @ self.x, self.w @ self.y]),
                np.array([self.w @ self.vx, self.w @ self.vy]))


__all__ = ["TrackerPF", "MotionGuess", "follow_command", "move"]
