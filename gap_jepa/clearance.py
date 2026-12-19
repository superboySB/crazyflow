"""Training-only action-chunk supervision in the principal frame of the aperture."""

import jax
import jax.numpy as jnp
from jax import Array

from zuanfeng import physics as ph
from zuanfeng import policy

K = 3
D = 8
sg = jax.lax.stop_gradient


def initialize(p: policy.Params, key: Array) -> None:
    """Attach a current-state readout and a separate 120 ms transition decoder."""
    a, b, c = jax.random.split(jax.random.fold_in(key, 7194), 3)
    p["forward.frame"] = jax.random.normal(a, (64, D)) * 0.025
    p["forward.frame_in"] = jax.random.normal(b, (64 + 4 * K, 128)) * 0.085
    p["forward.frame_out"] = jax.random.normal(c, (128, 64 + D)) * 0.016


def geometry(x: Array, margin: Array, v: Array, n: Array) -> Array:
    """Represent a pose relative to the lateral and narrow axes of its safe core.

    Four-vertex cores have a canonical first side. For sampled ellipses the
    principal axis follows from their centred second moments. This routine is
    restricted to the rectangular and elliptical curriculum.
    """
    c = v.swapaxes(-1, -2) @ v
    phi = 0.5 * jnp.arctan2(2 * c[:, 0, 1], c[:, 0, 0] - c[:, 1, 1])
    edge = v[:, 1] - v[:, 0]
    phi = jnp.where(n.sum(-1) == 4, jnp.arctan2(edge[:, 1], edge[:, 0]), phi)
    a, b = jnp.cos(phi), jnp.sin(phi)
    y, z = x[..., 1], x[..., 2]
    vy, vz = x[..., 8], x[..., 9]
    roll = ph.angles(x)[..., 0] - phi
    return sg(
        jnp.stack(
            [
                7 * (a * y + b * z),
                13 * (-b * y + a * z),
                a * vy + b * vz,
                -b * vy + a * vz,
                jnp.sin(2 * roll),
                jnp.cos(2 * roll),
                jnp.clip(18 * margin, -3.0, 2.0),
                x[..., 0],
            ],
            -1,
        )
    )


def loss(
    p: policy.Params, z: Array, u: Array, x: Array, margin: Array, v: Array, n: Array
) -> tuple[Array, Array]:
    """Predict latent and geometric displacement from measured states and command chunks."""
    g = geometry(x, margin, v, n)
    a = sg((u - p["center"]) / p["scale"])
    chunks = jnp.concatenate([a[i : i + len(u) - K] for i in range(K)], -1)
    state = z[:-K]
    inp = jnp.concatenate([state, chunks], -1)
    prediction = jax.nn.silu(inp @ p["forward.frame_in"]) @ p["forward.frame_out"]
    y = sg(z[K:] - state)
    # Most useful visual corrections are issued shortly before reaching the
    # wall. A soft risk gate further upweights small or negative clearances.
    weight = jnp.exp(-0.5 * ((x[:-K, :, 0] + 0.62) / 0.43) ** 2)
    weight *= 1.0 + jax.nn.sigmoid((0.02 - margin[K:]) / 0.02)
    weight = sg(weight / (weight.sum() + 1.0e-6))

    def huber(diff: Array) -> Array:
        return (weight * (jnp.sqrt(1.0 + diff**2) - 1.0).mean(-1)).sum()

    error = prediction[..., :64] - y
    latent = (weight * (error**2).mean(-1)).sum()
    readout = huber(state @ p["forward.frame"] - g[:-K])
    dynamics = huber(prediction[..., 64:] - (g[K:] - g[:-K]))
    return 6 * latent + 0.35 * readout + dynamics, jnp.stack([latent, readout, dynamics])
