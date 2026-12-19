"""Bias a continuing sidestep toward tangential travel when its estimated progress is low."""

import torch
import torch.nn.functional as F


def adjust(config, point, base, previous, risk, continuity):
    angle, factor, stay, side_threshold = config.repeat_interleave(
        len(point) // len(config), 0
    ).split(1, 1)
    x, y, p = previous.split(1, 1)
    # Last commanded motion projected onto today's body-relative target ray.
    dx, dy = x * p.cos() + y * p.sin(), y * p.cos() - x * p.sin()
    gain = (torch.cat((dx, dy), 1) * F.normalize(point, dim=1)).sum(1, keepdim=True)
    moving = (y.abs() > 0.051) & (x < 0.13)
    gate = ((0.075 - gain) / 0.075).clamp(0, 1) * moving
    side = torch.where(y.abs() > 0.051, y.sign(), p.sign())
    u, v = point.split(1, 1)
    gate = gate * torch.where(v * side > 0, side_threshold.clamp_max(1), torch.ones_like(gate))
    yaw = gate * side * angle
    a, b = u * yaw.cos() - v * yaw.sin(), u * yaw.sin() + v * yaw.cos()
    bearing = torch.atan2(b, a.clamp_min(0.02))
    speed = (0.30 * point.norm(dim=1, keepdim=True)).clamp_max(0.14)
    target = torch.cat(
        (
            speed * bearing.cos().clamp_min(0),
            (0.55 * speed * bearing.sin()).clamp(-0.05, 0.05),
            (0.58 * bearing).clamp(-0.23, 0.23),
        ),
        1,
    )
    return (
        torch.cat((a, b), 1),
        torch.where(gate > 0, target, base),
        risk * (1 + (factor - 1) * gate),
        continuity + gate * stay,
    )
