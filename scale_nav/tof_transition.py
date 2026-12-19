"""One-step action-conditioned ToF encoder with an obstacle-aware waypoint readout."""

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scale_nav.rollout import LIMITS
from scale_nav.tof_foundation import FoundationPlanner, motions

FORMAT = "tof-transition-v1"


def mlp(width, hidden, output):
    return nn.Sequential(
        nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, output)
    )


class ToFTransitionNet(nn.Module):
    """The latent state sees only range images. Actor context is supplied separately."""

    def __init__(self):
        super().__init__()
        self.register_buffer("limits", torch.tensor(LIMITS, dtype=torch.float32))
        self.risk = 0.0
        self.recovery = (0.0, 1.0, 0.0)
        self.view = mlp(96, 96, 48)
        self.project = mlp(4 * 48, 192, 96)
        self.intent = mlp(96 + 9, 160, 96)
        self.forward_head = mlp(96 + 6, 192, 96)
        self.actor = nn.Sequential(
            nn.Linear(96 * 3 + 9, 224),
            nn.SiLU(),
            nn.Linear(224, 160),
            nn.SiLU(),
            nn.Linear(160, 11),
        )
        self.danger = mlp(96 + 9, 128, 11)

    def load_checkpoint(self, state):
        self.load_state_dict(state["model"])
        self.risk = float(state.get("risk", 0.0))
        if not 0 <= self.risk <= 12:
            raise ValueError("Invalid risk weight")
        self.recovery = tuple(state.get("recovery", (0.0, 1.0, 0.0)))
        a, b, c = self.recovery
        if not (0 <= a <= 4 and 0 <= b <= 1 and 0 <= c <= 1):
            raise ValueError("Invalid detour settings")

    def encode(self, ranges):
        close = (1.0 - ranges / 1.6).relu()
        features = torch.cat(
            [
                close.flatten(2),
                close.amax(2),
                close.mean(2),
                close[:, :, 2:6].amax(2),
                close[:, :, 5:].mean(2),
            ],
            -1,
        )
        h = self.view(features).flatten(1)
        z = self.project(h)
        return F.layer_norm(z, (96,))

    def context(self, waypoint, base, previous):
        return torch.cat(
            (
                F.normalize(waypoint, dim=-1, eps=0.1),
                waypoint.norm(dim=-1, keepdim=True).clamp_max(4) / 4,
                base / self.limits,
                previous / self.limits,
            ),
            1,
        )

    def predict(self, z, issued, previous):
        return self.forward_head(torch.cat((z, issued / self.limits, previous / self.limits), 1))

    def inverse(self, z, dz, c):
        return self.actor(torch.cat((z, dz, z * dz, c), 1))

    def policy(self, z, c):
        h = torch.cat((z, c), 1)
        m = self.intent(h)
        return self.inverse(z, m, c), self.danger(h), m

    def forward(self, ranges, waypoint, base, previous):
        z = self.encode(ranges)
        scores, danger, _ = self.policy(z, self.context(waypoint, base, previous))
        return scores - self.risk * danger.sigmoid() if self.risk else scores

    def command(self, ranges, waypoint, base, previous):
        base = base.clamp(-self.limits, self.limits)
        logits = self(ranges, waypoint, base, previous)
        options = motions(base)
        if self.recovery != (0.0, 1.0, 0.0):
            # Penalize switching detour side at successive 4 Hz observations.
            # A lateral command above 5 cm is outside the direct tracker's range.
            continuity, rotation, back = self.recovery
            side = previous[:, 1:2]
            moving = (side.abs() > 0.051) & (previous[:, :1] < 0.13)
            switch = (options[:, :, 1] * side < 0) & moving
            switch[:, 0] = False
            logits = logits - continuity * switch.float() - back * (options[:, :, 0] < 0).float()
            # Hold the heading during a sidestep when taking a sharp turn.
            options[:, 1:, 2] = rotation * options[:, 1:, 2] + (1.0 - rotation) * base[:, None, 2]
        idx = logits.argmax(-1)[:, None, None].expand(-1, 1, 3)
        decision = options.gather(1, idx).squeeze(1)
        enabled = (base[:, :2].norm(dim=1) > 0.02) & (ranges.amin((1, 2, 3)) < 1.6)
        return torch.where(enabled[:, None], decision, base)


class TransitionPlanner(FoundationPlanner):
    """Stateless, frozen deployment. Body commands in forward/right metres and clockwise radians."""

    def __init__(self, path):
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        from scale_nav.tof_guard import FORMAT as GUARD
        from scale_nav.tof_guard import GuardNet

        if state["format"] not in (FORMAT, GUARD):
            raise ValueError("Unsupported ToF transition checkpoint")
        self.net = GuardNet() if state["format"] == GUARD else ToFTransitionNet()
        self.net.load_checkpoint(state)
        self.net.requires_grad_(False).eval()
