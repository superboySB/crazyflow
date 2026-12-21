"""Training-only transitions, independent scene generation and flight auditing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flight import actor as base
from flight import shapes, sim
from gap_jepa import (
    actor,
    filters,
    pulse,
    pulse_data,
    pulse_holdout,
    pulse_report,
    report,
    spatial,
    transit,
)


def test_holdout_starts_and_clearance() -> None:
    """No pilot or training overlap; a static aligned body must fit all openings."""
    data = pulse_holdout.plans()
    starts = pulse.starts(data)
    assert len(starts) == 2048
    assert starts.isdisjoint(pulse.starts(pulse_data.plans(32768, pulse_data.TRAIN_SEED)))
    assert starts.isdisjoint(pulse.starts(pulse_data.plans(2048, pulse_data.PILOT_SEED)))
    np.testing.assert_array_equal(np.bincount(data["family"] - 23), [512] * 4)
    angle = data["safe_roll"] / 2
    x = np.zeros((2048, 17), np.float32)
    x[:, 1:3] = data["safe_center"]
    x[:, 3] = np.sin(angle)
    x[:, 6] = np.cos(angle)
    outline = sim.polygon_outline(jnp.asarray(data["vertices"]), jnp.asarray(data["nverts"]))
    overlap, clearance = shapes.boundary(jnp.asarray(x), jnp.zeros(2048), outline)
    assert np.isfinite(outline[2]).all()
    assert np.all(overlap)
    assert float(clearance.min()) > 0.0379
    with pytest.raises(ValueError):
        pulse_holdout.plans(1025)


def test_layer_is_null_at_initialization_and_differentiable() -> None:
    """Expanding the image projection must keep the incoming flight policy."""
    path = pulse.source("initial", 63)
    deployed = base.load(path)
    extra = deployed.copy()
    with np.load(path) as f:
        replay = filters.expand(extra, f["check_x"])
        np.testing.assert_allclose(
            base.replay(extra, replay), f["check_u"], atol=2.0e-5, rtol=2.0e-5
        )
    rgb = jax.random.uniform(jax.random.key(11), (3, 60, 80, 3))
    rp = jnp.zeros((3, 2))
    command, _ = actor.step(deployed, rgb, rp, None)
    new, _ = actor.step(extra, rgb, rp, None)
    np.testing.assert_allclose(command, new, atol=2.0e-5)
    z = spatial.features(rgb, rp, body=True, bank=True)
    assert z.shape == (3, 1280 + 441)
    assert jnp.isfinite(z).all()
    assert spatial.has_body(extra) and filters.enabled(extra)
    sample = jnp.zeros((2, 16, 16)).at[:, 5:7, 2:14].set(1).at[:, 10:12, 2:14].set(1)
    scores = filters.scores(sample)
    assert scores.max() > 0.25
    grad = jax.grad(lambda y: jnp.sum(filters.scores(y)))(sample)
    assert jnp.isfinite(grad).all() and jnp.linalg.norm(grad) > 0


def test_conditioned_transition_only_backpropagates_to_sources() -> None:
    """The extra predictor must use causal actions and leave its labels detached."""
    p = {"center": jnp.zeros(4), "scale": jnp.ones(4)}
    transit.initialize(p, jax.random.key(11))
    z = jax.random.normal(jax.random.key(12), (14, 3, 64))
    m = 0.15 * z
    u = jax.random.normal(jax.random.key(13), (14, 3, 4))
    x = jnp.zeros((14, 3, 17)).at[..., 6].set(1).at[..., 0].set(-0.5).at[..., 7].set(2.0)
    v = jnp.asarray(pulse_data.plans(3, 8)["core_vertices"])

    def objective(z: jax.Array, m: jax.Array, u: jax.Array, x: jax.Array) -> jax.Array:
        return transit.loss(p, z, m, u, x, v)[0]

    loss, grads = jax.value_and_grad(objective, argnums=(0, 1, 2, 3))(z, m, u, x)
    assert loss != objective(z, m, jnp.roll(u, 1, axis=1), x)
    assert loss == objective(z, m, u.at[-1].add(0.8), x)
    for g in grads[:2]:
        assert jnp.linalg.norm(g) > 0
        np.testing.assert_array_equal(g[-transit.K :], 0.0)
    for g in grads[2:]:
        np.testing.assert_array_equal(g, 0.0)
    np.testing.assert_array_equal(transit.targets(x, v)[0], transit.targets(x, v)[-1])
    assert jnp.isfinite(jax.grad(lambda t: transit.approach(t, v).sum())(x)).all()


def test_audit_rejects_changed_counts_or_invalid_contact() -> None:
    """Reject omitted seeds, invalid states and misclassified overlap."""
    shape = (len(pulse.METHODS), 2, 5, 2048)
    data = {k: np.full(shape, k != "grounded", bool) for k in report.FIELDS}
    data["clearance"] = np.full(shape, 0.01, np.float32)
    pulse_report.check_rows(data)
    data["clearance"][1, 0, 3, 11] = -0.001
    with pytest.raises(ValueError, match="success"):
        pulse_report.check_rows(data)
    data["success"][1, 0, 3, 11] = False
    pulse_report.check_rows(data)
    data["passed"] = data["passed"][:, :, :4]
    with pytest.raises(ValueError, match="axes"):
        pulse_report.check_rows(data)
