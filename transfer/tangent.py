"""JAX port of the no-text branch of open_solved_jepa 06d9d05/src/cka_losses.py.

Copyright (c) 2026 Anonymous Authors. MIT, see LICENSE-open_solved_jepa.
"""

import jax.numpy as jnp
from jax import Array


def linear_cka(x: Array, y: Array, eps: float = 1e-6) -> Array:
    """Compute linear centered kernel alignment over the batch."""
    x = x - x.mean(0)
    y = y - y.mean(0)
    xy = jnp.square(x.T @ y).sum()
    xx = jnp.sqrt(jnp.maximum(jnp.square(x.T @ x).sum(), eps))
    yy = jnp.sqrt(jnp.maximum(jnp.square(y.T @ y).sum(), eps))
    return jnp.clip(xy / (xx * yy + eps), 0.0, 1.0)


def norm(x: Array) -> Array:
    """Match the reference derivative at the origin."""
    # Torch sets the gradient of norm(0) to zero. Do not backpropagate through sqrt(0).
    sq = jnp.square(x).sum(-1)
    return jnp.where(sq > 0, jnp.sqrt(jnp.where(sq > 0, sq, 1.0)), 0.0)


def direction(x: Array, y: Array) -> Array:
    """Average one minus cosine similarity over valid target displacements."""
    valid = norm(y) > 1e-4
    xn = x / jnp.maximum(norm(x), 1e-6)[:, None]
    yn = y / jnp.maximum(norm(y), 1e-6)[:, None]
    return jnp.where(valid, 1 - (xn * yn).sum(-1), 0.0).sum() / jnp.maximum(valid.sum(), 1)


def smooth_l1(x: Array, y: Array) -> Array:
    """Compute Smooth L1 with the reference transition at 0.05."""
    d = jnp.abs(x - y)
    return jnp.where(d < 0.05, 10 * d**2, d - 0.025).mean()


def tangent_hybrid_loss(m: Array, dz: Array) -> Array:
    """Use the reference train.py weights for sem_fiber=None."""
    m, dz = m.astype(jnp.float32), dz.astype(jnp.float32)
    pair = direction(m - jnp.roll(m, 1, 0), dz - jnp.roll(dz, 1, 0))
    return (
        direction(m, dz)
        + 2.0 * smooth_l1(m, dz)
        + smooth_l1(norm(m), norm(dz))
        + 0.6 * (1 - linear_cka(m, dz))
        + 0.5 * pair
    )
