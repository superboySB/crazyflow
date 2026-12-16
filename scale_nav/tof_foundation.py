"""Inertia-aware four-view local controller for 4 Hz fixed-height simulations."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scale_nav.rollout import LIMITS
from scale_nav.tof import MAX_RANGE_M

FORMAT = "tof-foundation-v1"


def motions(base):
    """One original command and five moving detours on either side."""
    speed = base[:, :2].norm(dim=-1).clamp(0.04, 0.14)
    original = base[:, 2]
    options = [base]
    for sign in (-1, 1):
        for fwd, lateral, yaw in (
            (0.95, 0.036, 0.09),
            (0.81, 0.064, 0.15),
            (0.49, 0.064, 0.21),
            (0.11, 0.064, 0.23),
            (-0.34, 0.053, 0.23),
        ):
            steer = (0.5 * original + sign * yaw).clamp(-0.23, 0.23)
            options.append(
                torch.stack((speed * fwd, torch.full_like(speed, sign * lateral), steer), -1)
            )
    return torch.stack(options, 1)


class FoundationNet(nn.Module):
    """Encode the four views in order, with row pooling for low and partial obstacles."""

    def __init__(self):
        super().__init__()
        self.register_buffer("limits", torch.tensor(LIMITS, dtype=torch.float32))
        self.view = nn.Sequential(nn.Linear(96, 80), nn.SiLU(), nn.Linear(80, 48))
        self.position = nn.Parameter(torch.randn(4, 48) * 0.02)
        self.state = nn.Sequential(nn.Linear(9, 64), nn.SiLU(), nn.Linear(64, 48))
        self.head = nn.Sequential(
            nn.Linear(297, 192), nn.SiLU(), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 11)
        )

    def forward(self, ranges, waypoint, base, previous):
        close = (1 - ranges / 1.35).relu()
        features = torch.cat(
            (
                close.flatten(2),
                close.amax(2),
                close.mean(2),
                close[:, :, 2:6].amax(2),
                close[:, :, 5:].mean(2),
            ),
            dim=-1,
        )
        views = self.view(features) + self.position
        state = torch.cat(
            (
                F.normalize(waypoint, dim=-1, eps=0.1),
                waypoint.norm(dim=-1, keepdim=True).clamp(max=4) / 4,
                base / self.limits,
                previous / self.limits,
            ),
            dim=1,
        )
        q = self.state(state)
        weights = ((views * q[:, None]).sum(-1, keepdim=True) / 48**0.5).softmax(1)
        return self.head(torch.cat((views.flatten(1), (weights * views).sum(1), q, state), dim=1))

    def command(self, ranges, waypoint, base, previous):
        base = base.clamp(-self.limits, self.limits)
        logits = self(ranges, waypoint, base, previous)
        idx = logits.argmax(-1)[:, None, None].expand(-1, 1, 3)
        decision = motions(base).gather(1, idx).squeeze(1)
        # Preserve a requested hover or in-place turn and pass through open space exactly.
        enabled = (base[:, :2].norm(dim=1) > 0.02) & (ranges.amin((1, 2, 3)) < 1.35)
        return torch.where(enabled[:, None], decision, base)


class FoundationPlanner:
    """Stateless CPU inference. Forward and right in metres, clockwise yaw in radians."""

    def __init__(self, path):
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        if ckpt["format"] != FORMAT:
            raise ValueError("Unsupported ToF foundation checkpoint")
        self.net = FoundationNet()
        self.net.load_state_dict(ckpt["model"])
        self.net.requires_grad_(False).eval()

    @torch.inference_mode()
    def __call__(self, ranges, waypoint, base, previous):
        args = []
        for value, shape in zip(
            (ranges, waypoint, base, previous), ((4, 8, 8), (2,), (3,), (3,)), strict=True
        ):
            array = np.asarray(value, dtype=np.float32)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Expected a finite input of shape {shape}")
            args.append(torch.from_numpy(array.copy())[None])
        if np.min(args[0].numpy()) < 0 or np.max(args[0].numpy()) > MAX_RANGE_M:
            raise ValueError("Expected ToF metres in [0,4]")
        result = self.net.command(*args)[0].numpy().astype(float)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite ToF command")
        return np.clip(result, -LIMITS, LIMITS)
