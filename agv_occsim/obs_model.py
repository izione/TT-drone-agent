"""Learned image observation model: log p(image | robot position) up to a constant per image.

A small U-Net maps the RGB image (H, W) to one map at full resolution: F[v, u] = score of "the robot's
centre is at pixel (u, v)", and to one score for "the robot is not in this image". Between pixels the score
is bilinear. The robot is a disc: its heading cannot be seen. Loss and use in the filter: drone_pf.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn


def _block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())


class ObsNet(nn.Module):
    def __init__(self, width: int = 32, depth: int = 3, coord: bool = True):
        super().__init__()
        self.coord = coord
        ch = [width * 2 ** i for i in range(depth)]
        cin = 3 + (2 if coord else 0)
        self.down = nn.ModuleList()
        for c in ch:
            self.down.append(_block(cin, c))
            cin = c
        self.mid = _block(ch[-1], ch[-1])
        self.up = nn.ModuleList()
        for c in reversed(ch[:-1]):
            self.up.append(_block(cin + c, c))
            cin = c
        self.head = nn.Conv2d(cin, 1, 1)
        self.out_head = nn.Linear(ch[-1], 1)

    def forward(self, img):
        """img: (B, 3, H, W) float in [0, 1]. Returns F (B, H, W), out (B,): score of "the robot is not in the image"."""
        x = (img - 0.5) / 0.25
        if self.coord:
            B, _, H, W = x.shape
            yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=x.device),
                                    torch.linspace(-1, 1, W, device=x.device), indexing="ij")
            x = torch.cat([x, xx.expand(B, 1, H, W), yy.expand(B, 1, H, W)], 1)
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = Fn.max_pool2d(x, 2)
        x = self.mid(x)
        out = self.out_head(x.mean((2, 3))).squeeze(1)
        for blk in self.up:
            x = Fn.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = blk(torch.cat([x, skips.pop()], 1))
        return self.head(x)[:, 0], out


def score(F, uv):
    """F (B, H, W) at pixel coordinates uv (B, M, 2), bilinear -> (B, M).
    Positions outside the image get the border value (drone_pf.py replaces it)."""
    H, W = F.shape[1:]
    g = torch.stack([2 * uv[..., 0] / W - 1, 2 * uv[..., 1] / H - 1], -1).unsqueeze(2)   # (B, M, 1, 2)
    return Fn.grid_sample(F[:, None], g, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, :, 0]


__all__ = ["ObsNet", "score"]
