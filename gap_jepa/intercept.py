"""Predict motion relative to the core when the camera is about to lose sight of it."""

import jax
import jax.numpy as jnp
from jax import Array

from zuanfeng import policy

from .transit import frame

sg = jax.lax.stop_gradient
K = 5


def initialize(p: policy.Params, key: Array) -> None:
    """Train a five-action effect model and a separate geometric change projection."""
    a, b, c, d = jax.random.split(jax.random.fold_in(key, 91901), 4)
    p["forward.origin"] = jax.random.normal(a, (64, 8)) * 0.065
    p["forward.future"] = jax.random.normal(b, (64 + 4 * K, 96)) * 0.1
    p["forward.end"] = jax.random.normal(c, (96, 72)) * 0.035
    p["forward.intent"] = jax.random.normal(d, (64, 8)) * 0.08


def code(x: Array, v: Array) -> Array:
    """Signed pose and roll embedding, stabilised at large position errors."""
    y, z, vy, vz, delta, phi = frame(x, v)
    return sg(
        jnp.stack(
            (
                jnp.tanh(14 * y),
                jnp.tanh(26 * z),
                jnp.sin(2 * delta),
                jnp.cos(2 * delta),
                jnp.tanh(2 * vy),
                jnp.tanh(2 * vz),
                jnp.broadcast_to(jnp.sin(2 * phi), y.shape),
                jnp.broadcast_to(jnp.cos(2 * phi), y.shape),
            ),
            -1,
        )
    )


def loss(p: policy.Params, z: Array, m: Array, u: Array, x: Array, v: Array) -> tuple[Array, Array]:
    """Emphasize decisions that change the predicted end pose at the wall."""
    before = z[:-K]
    after = sg(z[K:] - before)
    pose = code(x, v)
    change = pose[K:] - pose[:-K]
    commands = sg((u - p["center"]) / p["scale"])
    chunk = jnp.concatenate([commands[k : k + len(before)] for k in range(K)], -1)

    def predict(a: Array) -> Array:
        return (
            jax.nn.silu(jnp.concatenate((before, a), -1) @ p["forward.future"]) @ p["forward.end"]
        )

    pred = predict(chunk)
    fake = predict(jnp.roll(chunk, 1, axis=1))
    weight = sg(jax.nn.softmax(-0.5 * ((x[K:, :, 0] + 0.23) / 0.33) ** 2, axis=0))

    def error(a: Array) -> Array:
        return (weight * jnp.mean(a * a, -1)).sum(0).mean()

    geo = error(pred[..., 64:] - change)
    latent = error(pred[..., :64] - after)
    read = before @ p["forward.origin"]
    aligned = error(read - pose[:-K])
    future = error(read + pred[..., 64:] - pose[K:])
    tangent = error(m[:-K] @ p["forward.intent"] - change)
    return 0.9 * future + 0.7 * aligned + 0.35 * tangent + 0.35 * geo + 3 * latent, jnp.stack(
        [
            future,
            aligned,
            tangent,
            geo,
            latent,
            error(fake[..., 64:] - change),
            error(fake[..., :64] - after),
        ]
    )
