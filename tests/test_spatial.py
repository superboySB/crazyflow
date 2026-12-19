"""Check the shared image features, expanded observer and pocket curriculum."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flight import actor as old
from flight import shapes, sim
from gap_jepa import actor, curriculum, ensemble, report, spatial, visual_report


def test_spatial_translation_roll_and_gradients() -> None:
    y, x = np.mgrid[:60, :80]
    ink = ((np.abs(x - 40) == 9) & (abs(y - 31) <= 5)) | (
        (np.abs(y - 31) == 5) & (abs(x - 40) <= 9)
    )
    # The renderer blurs one-pixel bars. Use a two-pixel neighbourhood to
    # make the expected centre coverage independent of sub-pixel phase.
    ink = np.logical_or.reduce([ink, np.roll(ink, 1, axis=0), np.roll(ink, 1, axis=1)])
    rgb = jnp.asarray(ink[None, :, :, None] * np.array([0.15, 0.90, 1.0]), jnp.float32)
    phi = jnp.zeros((1, 2))
    f = spatial.features(rgb, phi)
    moved = jnp.roll(rgb, (9, -10), axis=(1, 2))
    np.testing.assert_allclose(f, spatial.features(moved, phi), atol=2e-5)
    assert not np.allclose(f, spatial.features(moved, jnp.array([[0.47, 0.1]])))
    assert f.shape == (1, 512) and f.max() > 0.9 and f.min() >= 0
    assert f.reshape(16, 16, 2)[8, 8, 1] > 0.5
    assert not jnp.any(spatial.features(jnp.zeros_like(rgb), phi))
    grad = jax.grad(lambda x: jnp.sum(spatial.features(x, phi) ** 2))(rgb)
    assert jnp.isfinite(grad).all() and jnp.linalg.norm(grad) > 0


def test_new_observer_matches_base_at_initialization() -> None:
    path = Path("flight/results/gc-rgb-nohist-long/bc-61.npz")
    initial = old.load(path)
    p = initial.copy()
    with np.load(path) as obs:
        check = spatial.extend(p, obs["check_x"])
        np.testing.assert_allclose(old.replay(p, check), obs["check_u"], rtol=2e-5, atol=2e-5)
    rgb = jax.random.uniform(jax.random.key(757), (2, 60, 80, 3))
    rp = jnp.array([[0.1, 0.1], [0.2, -0.1]])
    u, _ = old.step(initial, rgb, rp, None)
    upgraded, _ = actor.step(p, rgb, rp, None)
    np.testing.assert_allclose(u, upgraded, atol=2.0e-5)
    p["image.weight"] = p["image.weight"].at[:, spatial.THUMB :].set(0.025)
    changed, _ = actor.step(p, rgb, rp, None)
    assert not np.allclose(u, changed)
    stack = jax.tree.map(lambda x: jnp.stack([x] * 5), p)
    voted, _ = ensemble.step(stack, rgb, rp, None)
    np.testing.assert_allclose(changed, voted, atol=2.0e-5)


def test_procedural_pockets_are_ccw_and_admit_a_centered_attitude() -> None:
    d = curriculum.pockets(1024, 75365)
    curriculum.verify(d)
    v, n = d["vertices"], d["nverts"]
    assert set(n.tolist()) == {12, 16}
    assert np.all(v[np.arange(len(n)), n % 16] == v[:, 0])
    end = np.roll(v, -1, axis=1)
    assert ((v[..., 0] * end[..., 1] - v[..., 1] * end[..., 0]).sum(1) > 0).all()
    outlines = sim.polygon_outline(jnp.asarray(v), jnp.asarray(n))
    assert jnp.isfinite(outlines[2]).all()
    core = d["core_vertices"]
    x = core[:, 1] - core[:, 0]
    cov = core.transpose(0, 2, 1) @ core
    major = np.linalg.eigh(cov)[1][:, :, -1]
    x = np.where((d["core_nverts"] == 4)[:, None], x, major)
    angle = 0.5 * np.arctan2(x[:, 1], x[:, 0])
    states = jnp.zeros((len(v), 17)).at[:, 3].set(jnp.sin(angle)).at[:, 6].set(jnp.cos(angle))
    overlap, clearance = shapes.boundary(states, jnp.zeros(len(v)), outlines)
    assert overlap.all() and clearance.min() > 0.02


def test_single_and_vote_assessment_are_checked_independently() -> None:
    shape = (len(visual_report.ORDER), 2, 6, 2048)
    rows = {k: np.ones(shape, bool) for k in report.FIELDS}
    rows["grounded"][:] = False
    visual_report.verify(rows)
    rows["passed"][1, 1, 5, 123] = False
    with pytest.raises(ValueError, match="success"):
        visual_report.verify(rows)
    rows["success"][1, 1, 5, 123] = False
    visual_report.verify(rows)
    rows["valid"][1, 0, 2, 33] = False
    with pytest.raises(ValueError, match="Invalid flight"):
        visual_report.verify(rows)
