"""Paired-edge correlation on a roll-normalised 16 by 16 camera crop."""

from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from zuanfeng import policy

GRID = 7
ANGLES = 9
SIZE = GRID * GRID * ANGLES
BASE = 16 * 20 * 3 + 16 * 16 * 5


def enabled(p: policy.Params) -> bool:
    """Recognize either a single actor or the stacked ensemble."""
    return p["image.weight"].shape[-1] == BASE + SIZE


def expand(p: policy.Params, check: np.ndarray) -> np.ndarray:
    """Zero extension leaves the initial command function unchanged."""
    if enabled(p):
        return check
    if p["image.weight"].shape[-1] != BASE:
        raise ValueError("Need a body-support checkpoint")
    p["image.weight"] = jnp.pad(p["image.weight"], ((0, 0), (0, SIZE)))
    return np.concatenate((check, check[..., -SIZE:]), -1)


@cache
def templates() -> np.ndarray:
    """Score two parallel bars and a dark centre at three different scales."""
    coord = np.arange(16) - 7.5
    y, x = np.meshgrid(coord, coord, indexing="ij")
    origin = np.arange(GRID) - 3
    cy, cx, theta, h = np.meshgrid(
        origin,
        origin,
        np.linspace(-np.pi / 3, np.pi / 3, ANGLES),
        [1.45, 2.25, 3.05],
        indexing="ij",
    )
    u = x.reshape(1, -1) - cx.reshape(-1, 1)
    v = y.reshape(1, -1) - cy.reshape(-1, 1)
    s = np.sin(theta.reshape(-1, 1))
    c = np.cos(theta.reshape(-1, 1))
    along = u * c + v * s
    across = v * c - u * s
    h = h.reshape(-1, 1)
    half = 3.04 + 0.65 * h

    def normalized(a: np.ndarray) -> np.ndarray:
        return a / (1.0e-6 + a.sum(1, keepdims=True))

    strip = np.exp(-0.5 * (along / (0.72 * half)) ** 4)
    left = normalized(strip * np.exp(-0.5 * ((across - h) / 0.54) ** 2))
    right = normalized(strip * np.exp(-0.5 * ((across + h) / 0.54) ** 2))
    end = normalized(
        np.exp(-0.5 * ((np.abs(along) - half) / 0.66) ** 2 - 0.5 * (across / (0.85 * h)) ** 4)
    )
    interior = normalized(
        np.exp(-0.5 * (along / (half * 0.61)) ** 4 - 0.5 * (across / (h * 0.46)) ** 2)
    )
    return np.asarray(np.concatenate((left, right, end, interior), axis=0).T, np.float32)


def scores(ink: Array) -> Array:
    """Harmonic support requires light on both sides and penalizes internal edges."""
    x = ink.reshape(len(ink), -1) @ jnp.asarray(templates())
    a, b, c, d = jnp.split(x, 4, axis=-1)
    score = 2 * a * b / (a + b + 0.055) + 0.3 * c - 1.16 * d
    score = score.reshape(len(ink), SIZE, 3)
    score = (jax.nn.softmax(12 * score, -1) * score).sum(-1)
    # Bounded centred responses prevent very bright contours from saturating the GRU.
    return 3 * jnp.tanh(3 * jnp.maximum(score, 0.0) ** 2)
