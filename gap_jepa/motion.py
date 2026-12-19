"""Training-only action-conditioned forecasts over four command intervals."""

import jax
import jax.numpy as jnp
from jax import Array

from zuanfeng import physics as ph
from zuanfeng import policy

HORIZON = 4
TARGETS = 8


def initialize(p: policy.Params, key: Array) -> None:
    """Use the same prefix as the other training-only JEPA weights for export."""
    a, b = jax.random.split(jax.random.fold_in(key, 712))
    p["forward.motion_in"] = jax.random.normal(a, (64 + HORIZON * 4, 128)) * 0.08
    p["forward.motion_out"] = jax.random.normal(b, (128, 64 + TARGETS)) * 0.012


def forecast(p: policy.Params, z: Array, u: Array) -> Array:
    """Condition on the executed action chunk, never on the future observations."""
    k = HORIZON
    a = jax.lax.stop_gradient((u - p["center"]) / p["scale"])
    part = jnp.concatenate([a[j : j + len(z) - k] for j in range(k)], -1)
    x = jnp.concatenate((z[:-k], part), -1)
    return jax.nn.silu(x @ p["forward.motion_in"]) @ p["forward.motion_out"]


def targets(z: Array, x: Array) -> Array:
    """Align the end of each action chunk with the *next* camera observation."""
    k = HORIZON
    future = x[k:]
    pose = jnp.concatenate(
        (
            (future[..., :3] - x[:-k, :, :3]) * jnp.array([3.0, 9.0, 9.0]),
            future[..., 1:3] * 8.0,
            ph.angles(future)[..., :2] * 3.0,
            future[..., :1],
        ),
        -1,
    )
    return jax.lax.stop_gradient(jnp.concatenate((z[k:] - z[:-k], pose), -1))


def loss(p: policy.Params, z: Array, u: Array, x: Array) -> tuple[Array, Array]:
    """Use 160 ms dynamics and an auxiliary pose readout on pre-crossing frames."""
    residual = forecast(p, z, u) - targets(z, x)
    # Emphasize frames where a correction can still affect the traversal.
    weight = jax.lax.stop_gradient(jnp.exp(-0.5 * (x[:-HORIZON, :, 0] / 0.85) ** 2))
    weight = weight / (1e-6 + weight.sum())
    latent = (weight * (residual[..., :64] ** 2).mean(-1)).sum()
    motion = (weight * (jnp.sqrt(1.0 + residual[..., 64:] ** 2) - 1.0).mean(-1)).sum()
    return latent * 6.0 + motion, jnp.stack((latent, motion))
