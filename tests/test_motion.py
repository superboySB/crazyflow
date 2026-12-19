"""Causality checks for the four-step training-only forecaster."""

import jax
import jax.numpy as jnp
import numpy as np

from gap_jepa import motion


def test_chunk_alignment() -> None:
    t = 10
    n = jnp.arange(t, dtype=jnp.float32)
    x = jnp.zeros((t, 2, 17)).at[..., 6].set(1)
    x = x.at[..., 0].set(n[:, None]).at[..., 1].set(0.125 * n[:, None])
    z = jnp.broadcast_to(n[:, None, None], (t, 2, 64))
    y = motion.targets(z, x)
    assert y.shape == (t - 4, 2, 72)
    np.testing.assert_allclose(y[..., :64], 4.0)
    np.testing.assert_allclose(y[..., 64], 12.0)
    np.testing.assert_allclose(y[:, 0, -1], n[4:])
    np.testing.assert_allclose(y[:, 0, 67], n[4:])
    for grad in jax.grad(lambda a, b: motion.targets(a, b).sum(), argnums=(0, 1))(z, x):
        np.testing.assert_array_equal(grad, 0.0)


def test_training_predictor_causality() -> None:
    p = {"center": jnp.zeros(4), "scale": jnp.ones(4)}
    motion.initialize(p, jax.random.key(2))
    z = jnp.ones((9, 3, 64))
    u = jnp.zeros((9, 3, 4))
    y = motion.forecast(p, z, u)
    assert y.shape == (5, 3, 72)
    other = motion.forecast(p, z.at[1:].set(-5.0), u.at[4:].set(-5.0))
    np.testing.assert_array_equal(other[0], y[0])
    changed = motion.forecast(p, z, u.at[3].set(1.0))
    assert jnp.linalg.norm(y[0] - changed[0]) > 0
    x = jnp.zeros((9, 3, 17)).at[..., 6].set(1.0)
    grad = jax.grad(lambda a: motion.loss(p, a, u, x)[0])(z)
    assert jnp.isfinite(grad).all() and jnp.linalg.norm(grad) > 0
    assert all(k.startswith("forward.") for k in p.keys() - {"scale", "center"})
