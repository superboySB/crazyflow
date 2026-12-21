"""The narrow experiment uses a separate blind set and a training-only causal decoder."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flight import shapes, sim
from gap_jepa import intercept, narrow_data, pulse, pulse_data, pulse_holdout


def test_narrow_witness_and_identity() -> None:
    """Check every centred projection without a teacher policy or a success filter."""
    data = narrow_data.plans()
    pool = pulse.starts(data)
    assert len(pool) == 2048
    assert pool.isdisjoint(pulse.starts(pulse_holdout.plans()))
    assert pool.isdisjoint(pulse.starts(pulse_data.plans(24576, 502812, narrow=True)))
    assert pool.isdisjoint(pulse.starts(pulse_data.plans(2048, 730561, narrow=True)))
    assert np.all((data["half"][:, 1] >= 0.045) & (data["half"][:, 1] <= 0.069))
    np.testing.assert_array_equal(np.bincount(data["family"] - 27), [512] * 4)
    x = np.zeros((2048, 17), np.float32)
    x[:, 1:3] = data["safe_center"]
    x[:, 3] = np.sin(0.5 * data["safe_roll"])
    x[:, 6] = np.cos(0.5 * data["safe_roll"])
    outline = sim.polygon_outline(jnp.asarray(data["vertices"]), jnp.asarray(data["nverts"]))
    passed, clearance = shapes.boundary(jnp.asarray(x), jnp.zeros(2048), outline)
    assert np.isfinite(outline[2]).all()
    assert np.all(passed)
    assert float(clearance.min()) > 0.0249
    with pytest.raises(ValueError):
        narrow_data.plans(6)


def test_intercept_is_conditioned_and_labels_detached() -> None:
    """The final action has no observation target and cannot affect the loss."""
    p = {"center": jnp.zeros(4), "scale": jnp.ones(4)}
    intercept.initialize(p, jax.random.key(1))
    z = jax.random.normal(jax.random.key(2), (20, 3, 64))
    m = 0.5 * z
    x = jnp.zeros((20, 3, 17)).at[..., 6].set(1).at[..., 0].set(-0.35)
    u = jax.random.normal(jax.random.key(3), (20, 3, 4))
    v = jnp.asarray(pulse_data.plans(3, 6, narrow=True)["core_vertices"])

    def objective(z: jax.Array, m: jax.Array, u: jax.Array, x: jax.Array) -> jax.Array:
        return intercept.loss(p, z, m, u, x, v)[0]

    score, grad = jax.value_and_grad(objective, argnums=(0, 1, 2, 3))(z, m, u, x)
    assert score != objective(z, m, jnp.roll(u, 1, axis=1), x)
    assert score == objective(z, m, u.at[-1].add(1), x)
    for g in grad[:2]:
        assert jnp.linalg.norm(g) > 0
        np.testing.assert_array_equal(g[-intercept.K :], 0.0)
    for g in grad[2:]:
        np.testing.assert_array_equal(g, 0.0)
