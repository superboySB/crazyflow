"""Closed-loop JEPA shape stress and paired reporting checks."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flight import actor, shapes, sim
from gap_jepa import blind, ensemble, report, stress, tight, wings
from gap_jepa.train import alignment, shift
from zuanfeng import task


def test_irregular_shape_witness() -> None:
    shape = stress.stars(200, 88)
    angles = shape["safe_roll"]
    center = shape["safe_center"]
    v = shape["vertices"]
    assert np.max(np.abs(center)) > 0.08
    assert np.max(np.abs(angles)) > 0.9

    # Every pair of adjacent rays is ordered, but every outline includes a reflex vertex.
    def det(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    rel = v - center[:, None]
    assert (det(rel, np.roll(rel, -1, 1)) > 0).all()
    edges = np.roll(v, -1, 1) - v
    assert (det(edges, np.roll(edges, -1, 1)) < 0).any(axis=1).all()
    outline = sim.polygon_outline(jnp.asarray(v), jnp.asarray(shape["nverts"]))
    xyz = jnp.zeros((200, 17)).at[:, 1:3].set(center)
    xyz = xyz.at[:, 3].set(jnp.sin(angles / 2)).at[:, 6].set(jnp.cos(angles / 2))
    hit, margin = shapes.boundary(xyz, jnp.zeros(200), outline)
    assert hit.all()
    assert (margin > 0.0).all()


def test_tight_support() -> None:
    shapes = tight.random_shapes(200, 5171)
    assert shapes["vertices"].shape[1] == 12 and shapes["core_vertices"].shape[1] == 12
    assert np.all(
        np.linalg.norm(shapes["vertices"], axis=-1)
        >= np.linalg.norm(shapes["core_vertices"], axis=-1)
    )
    assert np.max(np.abs(shapes["offset"])) > 0.08
    assert task.N == 32


def test_jepa_delta_is_conditioned_on_current_command() -> None:
    rng = np.random.default_rng(10)

    def rand(*shape: int) -> jax.Array:
        return jnp.asarray(rng.normal(0, 0.1, shape).astype(np.float32))

    p = {
        "project.weight": rand(64, 64),
        "project.bias": rand(64),
        "forward.in": rand(68, 128),
        "forward.out": rand(128, 64),
        "center": jnp.zeros(4),
        "scale": jnp.ones(4),
        "intent.0.weight": rand(128, 64),
        "intent.0.bias": rand(128),
        "intent.2.weight": rand(64, 128),
        "intent.2.bias": rand(64),
    }
    h, u = rand(10, 4, 64), rand(10, 4, 4)
    assert not np.allclose(shift(p, h, u), shift(p, h, jnp.roll(u, 1, axis=1)))
    (loss, stats), g = jax.value_and_grad(alignment, has_aux=True)(p, h, u)
    assert jnp.isfinite(loss) and jnp.isfinite(stats).all()
    for k in ("forward.in", "forward.out", "intent.0.weight", "project.weight"):
        assert jnp.isfinite(g[k]).all() and jnp.linalg.norm(g[k]) > 0


def test_report_rejects_spoofed_success() -> None:
    test = {"sample_id": np.arange(2048)}
    for s in report.SPLITS:
        test[s + "_id"] = test["sample_id"]
        for field in report.FIELDS:
            a = np.ones((len(report.METHODS), len(report.SEEDS), 2048), dtype=bool)
            if field == "grounded":
                a[:] = False
            test[s + "_" + field] = a
    report.validate(test)
    test["stress_clearance"][0, 0, 1] = False
    with pytest.raises(ValueError, match="outcome"):
        report.validate(test)


def test_padded_aperture_closes_and_fits() -> None:
    gates = blind.gates(2048)
    assert np.array_equal(np.unique(gates["family"], return_counts=True)[1], np.full(4, 512))
    v = tight.padded(gates["vertices"], 24)
    n = gates["nverts"]
    np.testing.assert_array_equal(v[np.arange(len(n)), n], v[:, 0])
    assert np.all(np.linalg.norm(v[np.arange(len(n)), n - 1] - v[:, 0], axis=-1) > 0)
    outline = sim.polygon_outline(jnp.asarray(v), jnp.asarray(n))
    xyz = jnp.zeros((len(v), 17)).at[:, 1:3].set(gates["safe_center"])
    a = gates["safe_roll"] / 2
    xyz = xyz.at[:, 3].set(jnp.sin(a)).at[:, 6].set(jnp.cos(a))
    hit, margin = shapes.boundary(xyz, jnp.zeros(len(v)), outline)
    assert hit.all() and (margin > 0.03).all()


def test_wing_shapes_have_positive_winding_and_fit() -> None:
    gates = wings.wings(512, 172)
    v = gates["vertices"]
    u = np.roll(v, -1, axis=1)
    assert ((v[..., 0] * u[..., 1] - v[..., 1] * u[..., 0]).sum(1) > 0).all()
    assert set(gates["core_nverts"]) == {4, 12}
    outline = sim.polygon_outline(jnp.asarray(v), jnp.asarray(gates["nverts"]))
    assert jnp.isfinite(outline[2]).all()
    xyz = jnp.zeros((len(v), 17)).at[:, 6].set(1.0)
    axis = gates["core_vertices"][:, 1] - gates["core_vertices"][:, 0]
    angle = 0.5 * np.arctan2(axis[:, 1], axis[:, 0])
    xyz = xyz.at[:, 3].set(jnp.sin(angle)).at[:, 6].set(jnp.cos(angle))
    _, margin = shapes.boundary(xyz, jnp.zeros(len(v)), outline)
    assert (margin[gates["core_nverts"] == 4] > 0.03).all()


def test_shared_image_vote_uses_independent_histories() -> None:
    paths = [Path("flight/results/gc-rgb-nohist-long") / f"bc-{s}.npz" for s in report.SEEDS]
    ensemble_params = ensemble.load(paths)
    singles = [actor.load(f) for f in paths]
    states = [None] * 5
    combined = None
    for t in range(3):
        rgb = jax.random.uniform(jax.random.key(t), (2, 60, 80, 3))
        rp = jnp.array([[0.15, -0.12], [-0.2, 0.01]])
        pred, combined = ensemble.step(ensemble_params, rgb, rp, combined)
        out = []
        for i, single in enumerate(singles):
            control, states[i] = actor.step(single, rgb, rp, states[i])
            out.append(control)
        np.testing.assert_allclose(pred, np.mean(out, axis=0), atol=2e-5)
        np.testing.assert_allclose(combined[1], np.stack([s[1] for s in states]), atol=2e-5)
        assert not np.array_equal(combined[1][0], combined[1][1])
