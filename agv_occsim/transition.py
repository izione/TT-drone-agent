"""Learned transition model p_phi(z_t | z_{t-1}) of the differentiable PF, z = (x, y, vx, vy).

The drone knows neither the robot's odometry nor its dynamics, so there is no action. With s = |v|:
    speed change     ds ~ N(mu_phi(s), sd_s,phi(s)^2)
    turn of v        dh ~ N(0, sd_h,phi(s)^2)           left and right alike
    position         moved by the new velocity
The network sees the speed only, neither the position nor the direction: it cannot store the map. Initially mu = 0
and sd = ``sd0``, a random walk of speed and direction; with frozen parameters this is the "fixed" baseline.
Sampled by reparameterisation, so the gradient reaches phi through the particle states.
"""
from __future__ import annotations

import torch
from torch import nn

from .drone_tracker import MotionGuess, move


class VelocityTransition(nn.Module):
    def __init__(self, hidden: int = 32, sd0=(MotionGuess.v_step, MotionGuess.h_step)):
        super().__init__()
        self.register_buffer("log_sd0", torch.log(torch.tensor(sd0, dtype=torch.float32)))
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def change(self, s):
        """Speed s (...) -> mean of the speed change (...), standard deviations (..., 2) of speed and direction."""
        o = self.net(s[..., None])
        return 0.1 * o[..., 0], torch.exp(self.log_sd0 + 4.0 * torch.tanh(o[..., 1:] / 4.0))

    def forward(self, x, y, vx, vy, dt, z_v, z_h):
        mu, sd = self.change(torch.sqrt(vx * vx + vy * vy + 1e-12))
        return move(x, y, vx, vy, mu + sd[..., 0] * z_v, sd[..., 1] * z_h, dt, xp=torch)


__all__ = ["VelocityTransition"]
