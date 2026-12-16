"""Local four-view ToF controller for fixed-height, 4 Hz indoor simulation."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scale_nav.rollout import LIMITS
from scale_nav.tof import BODY_RAYS, MAX_RANGE_M

FORMAT = "tof-local-v1"
RADIUS = 0.12
# The simulator uses +Y left. The action/waypoint interface uses +Y right.
RAYS = BODY_RAYS * np.array([1, -1, 1], np.float32)


def primitives(base):
    """Nine one-step controls, including the original command and in-place turns."""
    x, y, yaw = base.unbind(-1)
    zero = torch.zeros_like(x)
    motions = [
        base,
        torch.stack((0.5 * x, 0.5 * y, yaw), -1),
        torch.stack((0.2 * x, 0.2 * y, yaw), -1),
    ]
    for side in (-1, 1):
        shift = zero + side * 0.06
        steer = (yaw * 0.45 + side * 0.15).clamp(-0.23, 0.23)
        motions.extend(
            (
                torch.stack((0.55 * x, shift, steer), -1),
                torch.stack((zero, shift, steer), -1),
                torch.stack((zero, zero, zero + side * 0.23), -1),
            )
        )
    return torch.stack(motions, 1)


class ToFPolicy(nn.Module):
    """Shared view encoder, state-to-view attention and a motion primitive classifier."""

    def __init__(self):
        super().__init__()
        self.register_buffer("limits", torch.tensor(LIMITS, dtype=torch.float32))
        self.register_buffer("rays", torch.from_numpy(RAYS).clone())
        self.view = nn.Sequential(nn.Linear(80, 48), nn.SiLU(), nn.Linear(48, 32))
        self.position = nn.Parameter(torch.randn(4, 32) * 0.02)
        self.query = nn.Sequential(nn.Linear(8, 48), nn.SiLU(), nn.Linear(48, 32))
        self.head = nn.Sequential(
            nn.Linear(200, 128), nn.SiLU(), nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 9)
        )

    def forward(self, ranges, waypoint, base, previous):
        # Each angular column contributes both its closest mid-height return and its mean.
        near = (1 - ranges / 1.1).relu()
        mid = near[:, :, 2:6]
        columns = torch.cat((near.flatten(2), mid.amax(2), mid.mean(2)), -1)
        views = self.view(columns) + self.position
        state = torch.cat(
            (F.normalize(waypoint, dim=1, eps=0.5), base / self.limits, previous / self.limits), 1
        )
        q = self.query(state)
        weights = ((views * q[:, None]).sum(-1, keepdim=True) / 32**0.5).softmax(1)
        fused = torch.cat((views.flatten(1), (views * weights).sum(1), q, state), 1)
        return self.head(fused)

    def free_distance(self, ranges, delta, radius):
        """Distance until the horizontal swept disk meets a measured mid-height return."""
        xy = (ranges[:, :, 2:6, :, None] * self.rays[:, 2:6, :, :2]).flatten(1, 3)
        unit = F.normalize(delta[:, :2], dim=-1, eps=1e-6)
        along = (xy * unit[:, None]).sum(-1)
        cross = xy[..., 0] * unit[:, None, 1] - xy[..., 1] * unit[:, None, 0]
        remaining = radius**2 - cross.square()
        first = along - remaining.clamp_min(0).sqrt()
        return (
            torch.where((along > 0.005) & (remaining > 0), first, MAX_RANGE_M).amin(1).clamp_min(0)
        )

    @staticmethod
    def network_motion(base, logits):
        choices = primitives(base)
        best = logits.argmax(-1)[:, None, None].expand(-1, 1, 3)
        return choices.gather(1, best).squeeze(1)

    def choose(self, ranges, base, logits):
        selected = self.network_motion(base, logits)
        speed = base[:, :2].norm(dim=-1)
        # Pass through open space and pure turns exactly, including an explicit hold.
        intervene = (speed > 0.001) & (self.free_distance(ranges, base, 0.225) < 3 * speed + 0.10)
        return torch.where(intervene[:, None], selected, base)

    def brake(self, ranges, delta):
        # Extra 4 cm of headroom on observed returns. Keep yaw available while braking.
        free = self.free_distance(ranges, delta, RADIUS + 0.04)
        factor = (free / delta[:, :2].norm(dim=1).clamp_min(1e-6)).clamp(max=1.0)
        return torch.cat((delta[:, :2] * factor[:, None], delta[:, 2:]), dim=1)

    def command(self, ranges, waypoint, base, previous, mode="tof"):
        base = base.clamp(-self.limits, self.limits)
        if mode == "brake":
            return self.brake(ranges, base)
        logits = self(ranges, waypoint, base, previous)
        if mode == "net":
            return self.network_motion(base, logits)
        if mode != "tof":
            raise ValueError(f"Unknown ToF mode {mode!r}")
        return self.brake(ranges, self.choose(ranges, base, logits))


class LocalPlanner:
    """Stateless CPU planner. Distances in metres, yaw in clockwise radians per step."""

    def __init__(self, path, mode="tof"):
        if mode not in ("tof", "brake", "net"):
            raise ValueError(f"Unknown ToF mode {mode!r}")
        self.mode = mode
        checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        if checkpoint["format"] != FORMAT:
            raise ValueError("Unsupported ToF planner checkpoint")
        self.net = ToFPolicy()
        self.net.load_state_dict(checkpoint["model"])
        self.net.requires_grad_(False).eval()
        if not torch.equal(self.net.rays, torch.from_numpy(RAYS)):
            raise ValueError("Unexpected sensor geometry")

    @torch.inference_mode()
    def __call__(self, ranges, waypoint, base, previous):
        args = []
        for value, shape in zip(
            (ranges, waypoint, base, previous), ((4, 8, 8), (2,), (3,), (3,)), strict=True
        ):
            array = np.asarray(value, dtype=np.float32)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Expected a finite input of shape {shape}")
            args.append(torch.tensor(array.copy())[None])
        if (args[0] < 0).any() or (args[0] > MAX_RANGE_M).any():
            raise ValueError("Expected ToF metres in [0,4]")
        delta = self.net.command(*args, mode=self.mode)[0].numpy().astype(float)
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite ToF command")
        return np.clip(delta, -LIMITS, LIMITS)
