"""Training-only forecasts of an aperture crossing in its own coordinate frame."""

import jax
import jax.numpy as jnp
from jax import Array

from zuanfeng import physics as ph
from zuanfeng import policy

K = 4
D = 16
sg = jax.lax.stop_gradient


def initialize(p: policy.Params, key: Array) -> None:
    """The pose readout and four-command predictor are never needed for deployment."""
    a, b, c, d = jax.random.split(jax.random.fold_in(key, 58911), 4)
    p["forward.readout"] = jax.random.normal(a, (64, D)) * 0.08
    p["forward.input"] = jax.random.normal(b, (64 + 4 * K, 128)) * 0.096
    p["forward.effect"] = jax.random.normal(c, (128, D + 64)) * 0.032
    p["forward.tangent"] = jax.random.normal(d, (64, D)) * 0.08


def frame(x: Array, v: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Project current position and velocities along the rectangular core's two axes."""
    edge = v[:, 1] - v[:, 0]
    phi = jnp.arctan2(edge[:, 1], edge[:, 0])
    c, s = jnp.cos(phi), jnp.sin(phi)
    y, z = x[..., 1], x[..., 2]
    vy, vz = x[..., 8], x[..., 9]
    angle = ph.angles(x)[..., 0] - phi
    return c * y + s * z, c * z - s * y, c * vy + s * vz, c * vz - s * vy, angle, phi


def approach(x: Array, v: Array) -> Array:
    """An extra loss for the physical-control ablation shared by both learners."""
    y, z, vy, vz, roll, _ = frame(x, v)
    eta = jnp.clip(-x[..., 0] / jnp.maximum(x[..., 7], 1.0), 0.0, 0.17)
    weight = sg(jax.nn.softmax(-0.5 * ((x[..., 0] + 0.10) / 0.155) ** 2, axis=0))
    drift = 210 * (y + 0.68 * eta * vy) ** 2 + 520 * (z + 0.68 * eta * vz) ** 2
    alignment = jnp.sin(roll + 0.45 * eta * x[..., 10]) ** 2
    return (
        weight
        * (drift + 0.49 * alignment + 0.024 * (vy**2 + vz**2) + 0.065 * (x[..., 7] - 2.06) ** 2)
    ).sum(0)


def targets(x: Array, v: Array) -> Array:
    """Rectangular-core orientation, body alignment and predicted lateral intercept."""
    y, z, vy, vz, roll, phi = frame(x, v)
    eta = jnp.clip(-x[..., 0] / jnp.maximum(x[..., 7], 1.0), 0.0, 0.175)
    one = jnp.ones_like(y)
    return sg(
        jnp.stack(
            [
                jnp.sin(2 * phi) * one,
                jnp.cos(2 * phi) * one,
                jnp.sin(2 * roll),
                jnp.cos(2 * roll),
                jnp.tanh(10 * y),
                jnp.tanh(17 * z),
                jnp.tanh(1.5 * vy),
                jnp.tanh(1.5 * vz),
                jnp.tanh(13 * (y + eta * vy)),
                jnp.tanh(22 * (z + eta * vz)),
                jnp.tanh(3 * x[..., 0]),
                jnp.tanh((x[..., 7] - 2) * 3),
                jnp.tanh(x[..., 10] / 4),
                jnp.tanh(x[..., 11] / 4),
                jnp.tanh(3 * ph.angles(x)[..., 1]),
                jnp.tanh(7 * (ph.angles(x)[..., 0] - phi)),
            ],
            -1,
        )
    )


def loss(p: policy.Params, z: Array, m: Array, u: Array, x: Array, v: Array) -> tuple[Array, Array]:
    """Align command-conditioned residuals with later states and estimated drift."""
    a = sg((u - p["center"]) / p["scale"])
    actions = jnp.concatenate([a[k : len(a) - K + k] for k in range(K)], -1)
    before = z[:-K]
    delta = sg(z[K:] - before)
    pose = targets(x, v)
    change = pose[K:] - pose[:-K]
    weight = sg(jax.nn.softmax(-0.5 * ((x[:-K, :, 0] + 0.55) / 0.49) ** 2, axis=0))

    def reduce(d: Array) -> Array:
        return (weight * jnp.mean(d * d, -1)).sum(0).mean()

    def predict(commands: Array) -> Array:
        inp = jnp.concatenate((before, commands), -1)
        return jax.nn.silu(inp @ p["forward.input"]) @ p["forward.effect"]

    pred = predict(actions)
    shuffled = predict(jnp.roll(actions, 1, axis=1))
    latent = reduce(pred[..., :64] - delta)
    physical = reduce(pred[..., 64:] - change)
    state = reduce(before @ p["forward.readout"] - pose[:-K])
    tangent = reduce(m[:-K] @ p["forward.tangent"] - change)
    return 5 * latent + physical + 0.7 * state + 0.35 * tangent, jnp.stack(
        [
            latent,
            physical,
            state,
            tangent,
            reduce(shuffled[..., :64] - delta),
            reduce(shuffled[..., 64:] - change),
        ]
    )
