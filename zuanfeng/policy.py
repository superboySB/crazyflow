"""Recurrent RGB and attitude policy shared by BPTT and closed-loop evaluation."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import physics as ph
from .deploy import _load

Params = dict[str, jax.Array]
SCALE = jnp.array([jnp.pi / 6, jnp.pi / 6, jnp.pi / 1.5, 0.5])
OFFSET = jnp.array([0.0, 0.0, 0.0, 0.5])


def load_policy(path: str | Path) -> Params:
    """Validate an RGB policy checkpoint and load its parameters as JAX arrays."""
    return jax.tree.map(jnp.asarray, _load(path))


def save(path: str | Path, params: Params) -> None:
    """Write the policy weights in the NPZ format used by the standalone NumPy actor."""
    np.savez(path, kind="rgb", **jax.device_get(params))


def empty_history(params: Params, batch: int) -> jax.Array:
    """Reset memory independently for each new episode."""
    return jnp.zeros((batch, params["recurrent_w"].shape[0]))


def _inputs(features: jax.Array, rp: jax.Array, prev: jax.Array) -> jax.Array:
    return jnp.concatenate((features, rp * 3.0, (prev - ph.NEUTRAL) * 3.0), -1)


def _forward(p: Params, obs: jax.Array, h: jax.Array) -> tuple[jax.Array, jax.Array]:
    def linear(x: jax.Array, name: str) -> jax.Array:
        return x @ p[name + "_w"] + p[name + "_b"]

    r, z, n = jnp.split(linear(linear(obs, "embed"), "gru"), 3, axis=-1)
    rr, rz, rn = jnp.split(linear(h, "recurrent"), 3, axis=-1)
    keep = jax.nn.sigmoid(z + rz)
    proposal = jnp.tanh(n + jax.nn.sigmoid(r + rr) * rn)
    h = keep * h + (1.0 - keep) * proposal
    latent = jnp.concatenate((jax.nn.elu(linear(h, "hidden")), obs[..., -6:]), -1)
    mu = jnp.tanh(linear(jax.nn.elu(linear(latent, "fuse")), "out"))
    return mu, h


def visual_step(
    params: Params, features: jax.Array, rp: jax.Array, prev: jax.Array, history: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Act on eight RGB features, roll/pitch and the most recently executed command."""
    mu, history = _forward(params, _inputs(features, rp, prev), history)
    return OFFSET + SCALE * mu, history
