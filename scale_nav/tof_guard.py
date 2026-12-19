"""Reflect the four ToF views and attenuate direct motion near high-cost alternatives."""

import torch

from scale_nav.tof_foundation import motions
from scale_nav.tof_transition import ToFTransitionNet

FORMAT = "tof-guard-v1"


def reflect(ranges, point, base, previous):
    return (
        ranges[:, (0, 3, 2, 1)].flip(-1),
        point * point.new_tensor([1.0, -1.0]),
        base * base.new_tensor([1.0, -1.0, -1.0]),
        previous * previous.new_tensor([1.0, -1.0, -1.0]),
    )


def undo(scores):
    return scores[:, (0, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5)]


class GuardNet(ToFTransitionNet):
    def __init__(self):
        super().__init__()
        self.register_buffer("horizon", None, persistent=False)
        self.register_buffer("bypass", None, persistent=False)
        self.register_buffer(
            "settings", torch.tensor([[0.0, 8.0, 4.0, 1.0, 0.0, 0.0, 0.0]]), persistent=False
        )

    def load_checkpoint(self, state):
        if state.get("format") != FORMAT:
            raise ValueError("Expected guard checkpoint")
        self.load_state_dict(state["model"])
        row = self.settings.new_tensor([state["settings"]])
        upper = row.new_tensor([0.5, 96.0, 16.0, 5.0, 0.8, 6.0, 1.0])
        if row.shape != (1, 7) or not ((row >= 0) & (row <= upper)).all():
            raise ValueError("Invalid guard configuration")
        self.settings = row
        self.horizon = None
        self.bypass = None
        if "bypass" in state:
            settings = row.new_tensor([state["bypass"]])
            if (
                settings.shape != (1, 4)
                or not ((settings >= 0) & (settings <= row.new_tensor([2.0, 2.0, 12.0, 2.0]))).all()
            ):
                raise ValueError("Invalid short detour")
            self.bypass = settings
        if "horizon" in state:
            horizon = row.new_tensor([state["horizon"]])
            if (
                horizon.shape != (1, 2)
                or not ((horizon >= 0) & (horizon <= row.new_tensor([128.0, 128.0]))).all()
                or state["config"]["supervised"]
            ):
                raise ValueError("Anticipation requires a trained forward model")
            self.horizon = horizon

    def forecast_cost(self, z, waypoint, previous, options):
        # Evaluate the next commanded state of each candidate, without adding observation history.
        def rotate(xy, angle):
            x, y = xy.unbind(-1)
            return torch.stack(
                (x * angle.cos() - y * angle.sin(), x * angle.sin() + y * angle.cos()), -1
            )

        n = options.shape[1]
        action = options.flatten(0, 1)
        prev = previous.repeat_interleave(n, 0)
        h = z.repeat_interleave(n, 0)
        pred = torch.nn.functional.layer_norm(h + self.predict(h, action, prev), (96,))
        delta = 0.29 * action[:, :2] + 0.74 * rotate(prev[:, :2], -prev[:, 2])
        point = rotate(waypoint.repeat_interleave(n, 0) - delta, -action[:, 2])
        angle = torch.atan2(point[:, 1], point[:, 0].clamp_min(0.02))
        speed = (0.30 * point.norm(dim=-1)).clamp_max(0.14)
        base = torch.stack(
            (
                speed * angle.cos().clamp_min(0),
                (0.55 * speed * angle.sin()).clamp(-0.05, 0.05),
                (0.58 * angle).clamp(-0.23, 0.23),
            ),
            1,
        )
        danger = (
            self.danger(torch.cat((pred, self.context(point, base, action)), 1))
            .sigmoid()
            .reshape(len(z), n, n)
        )
        low, straight = self.horizon.repeat_interleave(len(z) // len(self.horizon), 0).split(1, 1)
        return low * danger.amin(2) + straight * danger[:, :, 0]

    def command(self, ranges, waypoint, base, previous):
        if len(ranges) % len(self.settings):
            raise ValueError("Each inference setting needs an equal number of inputs")
        base = base.clamp(-self.limits, self.limits)
        length = len(ranges) // len(self.settings)
        mirror, risk, continuity, back, slow, commit, bend = self.settings.repeat_interleave(
            length, 0
        ).split(1, 1)
        nominal = base
        if self.bypass is not None:
            from scale_nav.tof_bypass import adjust

            waypoint, base, risk, continuity = adjust(
                self.bypass, waypoint, base, previous, risk, continuity
            )
        pair = (ranges, waypoint, base, previous)
        x, y, b, p = [torch.cat((v, w)) for v, w in zip(pair, reflect(*pair), strict=True)]
        latent = self.encode(x)
        scores, danger, _ = self.policy(latent, self.context(y, b, p))
        logits, flipped = scores.chunk(2)
        costs, flipped_cost = danger.chunk(2)
        logits = torch.lerp(logits, undo(flipped), mirror)
        danger = torch.lerp(costs, undo(flipped_cost), mirror).sigmoid()
        options = motions(base)
        side = previous[:, 1:2]
        moving = (side.abs() > 0.051) & (previous[:, :1] < 0.13)
        switch = (options[:, :, 1] * side < 0) & moving
        switch[:, 0] = False
        logits = (
            logits
            - risk * danger
            - continuity * switch.float()
            - back * (options[:, :, 0] < 0).float()
        )
        # Don't break a sidestep prematurely just because the direct command looks marginally better.
        logits[:, :1] -= commit * moving.float() * (danger[:, :1] * 5).clamp_max(1.0)
        if self.horizon is not None:
            logits = logits - self.forecast_cost(latent[: len(base)], waypoint, previous, options)
        idx = logits.argmax(-1, keepdim=True)
        decision = options.gather(1, idx[:, :, None].expand(-1, 1, 3)).squeeze(1)
        # Scale only positive forward speed. Retain the ability to turn or sidestep at a wall.
        strength = (danger[:, :1] * 2).clamp_max(1.0)
        decision[:, :1] -= slow * strength * decision[:, :1].relu()
        decision[:, 2:3] = (decision[:, 2:3] + bend * decision[:, 1:2] * (idx != 0)).clamp(
            -0.26, 0.26
        )
        enabled = (nominal[:, :2].norm(dim=1) > 0.02) & (ranges.amin((1, 2, 3)) < 1.6)
        return torch.where(enabled[:, None], decision, nominal)
