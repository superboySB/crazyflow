"""Tests for directional support and backward compatibility at zero initialization."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from flight import actor as legacy
from gap_jepa import actor, ensemble, spatial


def test_body_directional_support() -> None:
    """An elongated horizontal strip supports a different roll than its transpose."""
    strip = jnp.zeros((16, 16)).at[7:10, 2:15].set(1)
    channels = jnp.stack((strip, strip.T, jnp.zeros_like(strip)))
    target = spatial.body_maps(jnp.zeros_like(channels), channels).reshape(3, 16, 16, 3)
    assert target[0, 8, 8, 0] > 0.8 and target[1, 8, 8, 0] > 0.8
    assert target[0, 8, 8, 1] > 1.5 and target[1, 8, 8, 1] < -1.5
    assert abs(target[0, 8, 8, 2]) < 1e-5
    np.testing.assert_array_equal(target[2], 0.0)
    mask = jnp.zeros_like(channels).at[:, 8, 8].set(1)
    damaged = spatial.body_maps(mask, channels).reshape(3, 16, 16, 3)
    assert damaged[0, 8, 8, 0] < 0.5 * target[0, 8, 8, 0]


def test_body_maps_have_finite_gradients_and_rotation() -> None:
    """A changed camera roll changes the orientation maps while preserving shape."""
    key = jax.random.key(431)
    rgb = jax.random.uniform(key, (2, 60, 80, 3))
    tilt = jnp.asarray([[0.0, 0.0], [-0.23, 0.09]])
    maps = spatial.features(rgb, tilt, body=True)
    assert maps.shape == (2, spatial.N_FEATURES + spatial.BODY_FEATURES)
    np.testing.assert_allclose(maps[:, :512], spatial.features(rgb, tilt))
    assert not jnp.allclose(maps[:, 512:], spatial.features(rgb, -tilt, body=True)[:, 512:])
    grad = jax.grad(lambda x: jnp.sum(spatial.features(x, tilt, body=True)[:, 512:] ** 2))(rgb)
    assert jnp.isfinite(grad).all() and jnp.linalg.norm(grad) > 0


def test_body_keeps_crop_policy_at_start() -> None:
    """The first action and replay must agree before training the extra weights."""
    path = Path("flight/results/gc-rgb-nohist-long/bc-61.npz")
    p = legacy.load(path)
    with np.load(path) as f:
        check = spatial.extend(p, f["check_x"])
    base = p.copy()
    test = spatial.extend_body(p, check)
    np.testing.assert_allclose(legacy.replay(base, check), legacy.replay(p, test), atol=2e-5)
    rgb = jax.random.uniform(jax.random.key(76), (2, 60, 80, 3))
    tilt = jnp.array([[0.0, 0.0], [0.3, -0.1]])
    expected, _ = actor.step(base, rgb, tilt, None)
    actual, _ = actor.step(p, rgb, tilt, None)
    np.testing.assert_allclose(actual, expected, atol=2e-5)
    p["image.weight"] = p["image.weight"].at[:, -spatial.BODY_FEATURES :].set(0.004)
    new, _ = actor.step(p, rgb, tilt, None)
    assert not np.allclose(expected, new)
    stack = jax.tree.map(lambda x: jnp.stack([x] * 5), p)
    average, _ = ensemble.step(stack, rgb, tilt, None)
    np.testing.assert_allclose(average, new, atol=2e-5)


def test_blind_audit_rejects_wrong_ids_contacts_and_missing_seed() -> None:
    """Each initial state, ensemble and seed counts exactly once."""
    import pytest

    from gap_jepa import holdout, report

    rows = {"ids": np.arange(2048), "family": np.arange(2048) % 4 + 19}
    for m in holdout.POLICIES:
        shape = (2, 1 if m.endswith("-vote") else 5, holdout.N)
        for k in report.FIELDS:
            rows[f"{m}_{k}"] = np.full(shape, k != "grounded", dtype=bool)
        rows[m + "_clearance"] = np.full(shape, 0.02, dtype=np.float32)
    holdout.check_results(rows)
    rows["ids"][0] = 1
    with pytest.raises(AssertionError):
        holdout.check_results(rows)
    rows["ids"][0] = 0
    rows["body-no-vote_clearance"][0, 0, 0] = -0.01
    with pytest.raises(AssertionError):
        holdout.check_results(rows)
    rows["body-no-vote_success"][0, 0, 0] = False
    holdout.check_results(rows)
    rows["body-jepa_valid"] = rows["body-jepa_valid"][:, :4]
    with pytest.raises(ValueError, match="number"):
        holdout.check_results(rows)
