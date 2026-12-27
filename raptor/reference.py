"""Smooth hover, acquisition, and two full planar figure eights."""

import jax.numpy as j


def eight(t, period=6.0, radius=1.0, phase=0.0):
    angle = 2 * j.pi * (t - 6.0) / period + phase
    w = 2 * j.pi / period
    u = j.clip((t - 3.0) / 3.0, 0.0, 1.0)
    a = radius * u**3 * (10 + u * (-15 + 6 * u))
    da = radius * 10 * (u * (1 - u)) ** 2
    x = j.sin(angle)
    y = 0.5 * j.sin(2 * angle)
    return j.stack(
        (
            a * x,
            a * y,
            j.ones_like(x),
            a * w * j.cos(angle) + da * x,
            a * w * j.cos(2 * angle) + da * y,
            j.zeros_like(x),
        ),
        axis=-1,
    )
