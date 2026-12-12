"""Recurrent RGB and attitude policy shared by BPTT and closed-loop evaluation."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import deploy
from . import physics as ph
from .deploy import HEADS, _load, head_name

Params = dict[str, jax.Array]
SCALE = jnp.array([jnp.pi / 6, jnp.pi / 6, jnp.pi / 1.5, 0.5])
WIDE_SCALE = jnp.array([jnp.deg2rad(50.0), jnp.deg2rad(50.0), jnp.pi / 1.5, 0.5])
ACRO_SCALE = jnp.array([jnp.deg2rad(80.0), jnp.deg2rad(80.0), jnp.pi / 1.5, 0.5])
RATE_SCALE = jnp.array([6.0, 6.0, jnp.pi / 1.5, 0.5])
FAST_SCALE = jnp.array([10.0, 10.0, jnp.pi / 1.5, 0.5])
RATE_HISTORY = jnp.array([0.3, 0.3, 3.0, 3.0])
OFFSET = jnp.array([0.0, 0.0, 0.0, 0.5])


def is_rate(params: Params) -> bool:
    """Identify the common interface statically, including mixed rate limits."""
    return control_name(params).startswith("rate")


def widen_rate(params: Params) -> Params:
    """Increase the p and q command range from six to ten rad/s."""
    if head_name(params) != "rate":
        raise ValueError("rate expansion requires a six rad/s rate checkpoint")
    result = params.copy()
    for suffix in ("_w", "_b"):
        result["rate10" + suffix] = result.pop("rate" + suffix).at[..., :2].multiply(0.55)
    return result


def control_name(params: Params) -> str:
    """Return the physical command convention of the saved actor."""
    return deploy.control_name(params)


def widen_attitude(params: Params, limit: int = 50) -> Params:
    """Extend the target angle range while matching the slope at zero."""
    if is_rate(params):
        raise ValueError("attitude ablation requires an attitude checkpoint")
    original = head_name(params)
    before = {"out": 30, "wide": 50, "acro": 80}[original]
    if limit not in (50, 80) or before > limit:
        raise ValueError("widen the attitude limit to 50 or 80 degrees")
    if before == limit:
        return params
    dest = "wide" if limit == 50 else "acro"
    result = params.copy()
    for suffix in ("_w", "_b"):
        result[dest + suffix] = result.pop(original + suffix).at[..., :2].multiply(before / limit)
    return result


def init_rate(key: jax.Array) -> Params:
    """Random RGB GRU initialization with small outputs around hover."""
    dims = {
        "embed": (14, 128),
        "gru": (128, 288),
        "recurrent": (96, 288),
        "hidden": (96, 96),
        "fuse": (102, 128),
        "rate": (128, 4),
    }
    params = {}
    for k, (name, (n, m)) in zip(jax.random.split(key, len(dims)), dims.items(), strict=True):
        scale = 0.025 if name == "rate" else 1.0
        params[name + "_w"] = jax.random.normal(k, (n, m)) * (scale / n**0.5)
        params[name + "_b"] = jnp.zeros(m)
    params["rate_b"] = params["rate_b"].at[3].set(jnp.arctanh(2 * ph.HOVER - 1))
    return params


def load_policy(path: str | Path) -> Params:
    """Validate an RGB policy checkpoint and load its parameters as JAX arrays."""
    return jax.tree.map(jnp.asarray, _load(path))


def save(path: str | Path, params: Params) -> None:
    """Write the policy weights in the NPZ format used by the standalone NumPy actor."""
    if "thresholds" in params:
        kind = "rgb_multi"
    else:
        kind = next(k for k, v in HEADS.items() if v == head_name(params))
    np.savez(path, kind=kind, **jax.device_get(params))


def empty_history(params: Params, batch: int) -> jax.Array:
    """Reserve one extra slot for a bundle's per-flight, one-based expert index."""
    width = max(p["recurrent_w"].shape[0] for p in deploy.experts(params))
    return jnp.zeros((batch, width + int("thresholds" in params)))


def _inputs(
    features: jax.Array, rp: jax.Array, prev: jax.Array, *, rate: bool = False
) -> jax.Array:
    return jnp.concatenate(
        (features, rp * 3.0, (prev - ph.NEUTRAL) * (RATE_HISTORY if rate else 3.0)), -1
    )


def _forward(p: Params, obs: jax.Array, h: jax.Array) -> tuple[jax.Array, jax.Array]:
    def linear(x: jax.Array, name: str) -> jax.Array:
        return x @ p[name + "_w"] + p[name + "_b"]

    r, z, n = jnp.split(linear(linear(obs, "embed"), "gru"), 3, axis=-1)
    rr, rz, rn = jnp.split(linear(h, "recurrent"), 3, axis=-1)
    keep = jax.nn.sigmoid(z + rz)
    proposal = jnp.tanh(n + jax.nn.sigmoid(r + rr) * rn)
    h = keep * h + (1.0 - keep) * proposal
    latent = jnp.concatenate((jax.nn.elu(linear(h, "hidden")), obs[..., -6:]), -1)
    mu = jnp.tanh(linear(jax.nn.elu(linear(latent, "fuse")), head_name(p)))
    return mu, h


def _act(params: Params, obs: jax.Array, history: jax.Array) -> tuple[jax.Array, jax.Array]:
    mu, history = _forward(params, obs, history)
    scale = {
        "out": SCALE,
        "rate": RATE_SCALE,
        "wide": WIDE_SCALE,
        "acro": ACRO_SCALE,
        "rate10": FAST_SCALE,
    }[head_name(params)]
    return OFFSET + scale * mu, history


def visual_step(
    params: Params, features: jax.Array, rp: jax.Array, prev: jax.Array, history: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Act on RGB moments and roll/pitch, latching any expert choice on the first frame."""
    obs = _inputs(features, rp, prev, rate=is_rate(params))
    if "thresholds" not in params:
        return _act(params, obs, history)

    index = history[..., -1:]
    first = deploy.route_index(features, rp, params["thresholds"], jnp)
    index = jnp.where(index == 0, first[..., None] + 1, index)
    # Evaluate the small GRUs as dense batches. Gathering individual matrices for
    # every environment would replicate the weights across the entire batch.
    action, memory = jnp.zeros_like(prev), history[..., :-1]
    for i, actor in enumerate(deploy.experts(params), start=1):
        width = actor["recurrent_w"].shape[0]
        u, h = _act(actor, obs, history[..., :width])
        padded = jnp.concatenate((h, history[..., width:-1]), -1)
        action = jnp.where(index == i, u, action)
        memory = jnp.where(index == i, padded, memory)
    return action, jnp.concatenate((memory, index), -1)
