"""Causal policy, training-only forward model, and explicitly separated history channels."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tangent import tangent_hybrid_loss

Input = jax.Array | np.ndarray
Layer = tuple[jax.Array, jax.Array]
Network = tuple[Layer, Layer]
Params = dict[str, Network]


def split_history(x: Input) -> tuple[Input, Input]:
    """Keep previous commands available for control, outside both endpoint embeddings."""
    if x.shape[-1] == 65:
        return jnp.concatenate([x[..., :37], x[..., 57:]], -1), x[..., 37:57]
    if x.shape[-1] != 344:
        raise ValueError(f"Expected 65 or 344 channels, got {x.shape}")
    h = x[..., :280].reshape(*x.shape[:-1], 10, 28)
    obs = jnp.concatenate([h[..., :20], h[..., 24:]], -1).reshape(*x.shape[:-1], 240)
    return jnp.concatenate([obs, x[..., 280:]], -1), h[..., 20:24].reshape(*x.shape[:-1], 40)


def initialize(seed: int, width: int) -> Params:
    """Draw equal starting weights for every arm of a training seed."""
    rng = np.random.default_rng(seed)

    def layer(i: int, o: int, scale: float = 1.0) -> Layer:
        w = rng.standard_normal((i, o)) * (scale / np.sqrt(i))
        return jnp.asarray(w, jnp.float32), jnp.zeros(o, jnp.float32)

    obs, hist = split_history(jnp.zeros(width))
    in_size = 64 + hist.size
    return {
        "enc": (layer(obs.size, 64), layer(64, 64)),
        "motion": (layer(in_size, 64), layer(64, 64, 0.3)),
        "decoder": (layer(in_size + 64, 64), layer(64, 4, 0.1)),
        "forward": (layer(in_size + 4, 64), layer(64, 64, 0.1)),
    }


def dense(layer: Layer, x: Input) -> jax.Array:
    """Apply a single affine transformation."""
    w, b = layer
    return x @ w + b


def mlp(net: Network, x: Input) -> jax.Array:
    """Evaluate the two layers with an ELU hidden activation."""
    return dense(net[1], jax.nn.elu(dense(net[0], x)))


def encode(p: Params, x: Input) -> tuple[jax.Array, Input]:
    """Return the sensor embedding and unencoded action history."""
    sensors, hist = split_history(x)
    return jnp.tanh(mlp(p["enc"], sensors)), hist


def deploy(p: Params, x: Input) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return raw commands, shared state, context and predicted tangent."""
    z, h = encode(p, x)
    c = jnp.concatenate((z, h), -1)
    m = mlp(p["motion"], jax.lax.stop_gradient(c))
    raw = mlp(p["decoder"], jnp.concatenate((c, m), -1))
    return raw, z, c, m


def action(p: Params, x: Input) -> jax.Array:
    """Produce the four normalized commands in [-1, 1]."""
    return jnp.tanh(deploy(p, x)[0])


def loss(
    p: Params, x: Input, u: Input, nxt: Input, weights: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return the weighted training loss and the four unweighted terms."""
    raw, z, c, m = deploy(p, x)
    dz = encode(p, nxt)[0] - z
    raw_local = mlp(p["decoder"], jnp.concatenate((c, dz), -1))
    fwd = mlp(p["forward"], jnp.concatenate((c, u), -1))
    terms = jnp.stack(
        [
            jnp.mean((jnp.tanh(raw) - u) ** 2),
            jnp.mean((jnp.tanh(raw_local) - u) ** 2),
            jnp.mean((fwd - dz) ** 2),
            tangent_hybrid_loss(m, jax.lax.stop_gradient(dz)),
        ]
    )
    return terms @ weights, terms


def save(path: Path, p: Params, sample: np.ndarray) -> None:
    """Save deployment parameters and a small inference check."""
    arrays = {
        f"{name}_{i}_{j}": np.asarray(value)
        for name, net in p.items()
        if name != "forward"
        for i, layer in enumerate(net)
        for j, value in enumerate(layer)
    }
    np.savez_compressed(path, x=sample, u=np.asarray(action(p, sample)), **arrays)


def load(path: Path) -> Params:
    """Restore only the modules needed for control."""
    with np.load(path, allow_pickle=False) as f:
        return {
            name: tuple(
                tuple(jnp.asarray(f[f"{name}_{i}_{j}"]) for j in range(2)) for i in range(2)
            )
            for name in ("enc", "motion", "decoder")
        }
