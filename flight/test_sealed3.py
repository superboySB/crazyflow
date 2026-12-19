"""CPU-only geometric validation of sealed3 without loading an actor or a trajectory."""

from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from . import sealed3, shapes, sim


@pytest.fixture(scope="module")
def cohort() -> dict:
    """Generate all four families once for the geometry tests."""
    return sealed3.gates()


def test_unfiltered_initial_states(cohort: dict) -> None:
    """Recover the exact original draw, including the order of the starts."""
    d = cohort
    n = sealed3.N
    assert (n, sealed3.SEED, sealed3.ENVIRONMENT) == (2048, 426058, 4403)
    rng = np.random.default_rng(426058)
    for name, lo, hi in [
        ("pos", [-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3]),
        ("vel", [1.8, -0.2, -0.2], [2.2, 0.2, 0.2]),
    ]:
        np.testing.assert_array_equal(d[name], rng.uniform(lo, hi, (n, 1, 3)).astype(np.float32))
    starts = np.concatenate([d[k][:, 0] for k in ("pos", "vel")], axis=-1)
    assert len(np.unique(starts.round(5), axis=0)) == n
    np.testing.assert_array_equal(d["sample_id"], np.arange(n))
    np.testing.assert_array_equal(np.bincount(d["family"] - 19), [512] * 4)
    for kind, size in enumerate([24, 20, 28, 32], 19):
        assert (d["nverts"][d["family"] == kind] == size).all()
    assert np.abs(d["safe_center"]).max() < 0.085
    assert np.abs(d["safe_roll"]).max() < np.deg2rad(55)


def test_packed_contours(cohort: dict) -> None:
    """Test simplicity, winding and empty visibility kernel after float32 conversion."""
    d = cohort
    for size in np.unique(d["nverts"]):
        packed = d["vertices"][d["nverts"] == size]
        assert (packed[:, size:] == packed[:, :1]).all()
        v = packed[:, :size].astype(np.float64)
        end = np.roll(v, -1, axis=1)
        edge = end - v
        length = np.linalg.norm(edge, axis=-1)
        assert length.min() > 0.004

        def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        assert (cross(v, end).sum(1) > 0).all()
        i, j = np.triu_indices(size, k=2)
        keep = j - i < size - 1
        i, j = i[keep], j[keep]
        a, b = v[:, i], end[:, i]
        c, e = v[:, j], end[:, j]
        meets = (cross(b - a, c - a) * cross(b - a, e - a) <= 0) & (
            cross(e - c, a - c) * cross(e - c, b - c) <= 0
        )
        overlap = (
            np.maximum(np.minimum(a, b), np.minimum(c, e))
            <= np.minimum(np.maximum(a, b), np.maximum(c, e))
        ).all(-1)
        assert not (overlap & meets).any()
        # If a point inside the polygon could see every edge it would satisfy
        # both n_i.q <= n_i.v_i and n_j.q <= n_j.v_j. The sum is impossible.
        normals = np.stack((edge[..., 1], -edge[..., 0]), -1) / length[..., None]
        h = (normals * v).sum(-1)
        radius = np.linalg.norm(v, axis=-1).max(1)
        allowance = radius[:, None] * np.linalg.norm(normals[:, i] + normals[:, j], axis=-1)
        assert ((h[:, i] + h[:, j] + allowance).min(1) < -0.16).all()


def test_static_aligned_box(cohort: dict) -> None:
    """Confirm the requested 30 mm margin by two independent geometric tests."""
    d = cohort
    theta = d["safe_roll"].astype(np.float64)
    c, s = np.cos(theta), np.sin(theta)
    axes = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), 1)
    # An inflated local box lies within the polygon if its centre has winding
    # one and every edge lies strictly outside at least one box axis.
    for count in np.unique(d["nverts"]):
        idx = d["nverts"] == count
        centered = d["vertices"][idx, :count] - d["safe_center"][idx, None]
        v = centered @ axes[idx].swapaxes(-1, -2)
        end = np.roll(v, -1, axis=1)
        turns = np.arctan2(v[..., 0] * end[..., 1] - v[..., 1] * end[..., 0], (v * end).sum(-1))
        np.testing.assert_allclose(turns.sum(1), 2 * np.pi)
        gap = np.maximum(np.minimum(v, end), -np.maximum(v, end)) - [0.07, 0.02]
        assert (gap.max(-1) > 0.03).all()
    # The actual simulator uses a full projected 3D box and the segment SAT.
    with jax.default_device(jax.devices("cpu")[0]):
        outline = sim.polygon_outline(jnp.asarray(d["vertices"]), jnp.asarray(d["nverts"]))
        x = np.zeros((sealed3.N, 17), dtype=np.float32)
        x[:, 1:3] = d["safe_center"]
        x[:, 3], x[:, 6] = np.sin(theta / 2), np.cos(theta / 2)
        overlap, clearance = shapes.boundary(jnp.asarray(x), jnp.zeros(sealed3.N), outline)
        assert bool(overlap.all())
        assert np.isfinite(outline[2]).all()
        assert float(clearance.min()) > 0.038


def test_generator_guards() -> None:
    """Refuse ambiguous family IDs or an unbalanced cohort."""
    with pytest.raises(ValueError):
        sealed3.gates(n=9)
    with pytest.raises(ValueError):
        sealed3.branch(23, np.random.default_rng(9))


def test_disjoint_starts(cohort: dict) -> None:
    """Check all original archives and any locally materialized training/test splits."""

    def starts(d: Mapping[str, np.ndarray]) -> set:
        x = np.concatenate([d[k][:, 0] for k in ("pos", "vel")], axis=-1)
        return set(map(tuple, x.round(5)))

    current = starts(cohort)
    original = [Path("trajectory/data") / f"{tag}.npz" for tag in ("flights", "pilot", "test")]
    root = Path("outputs/osjg")
    extra = [root / f"{tag}.npz" for tag in ("blind", "sealed", "sealed2", "stress")]
    extra += [
        root / group / f"{tag}.npz"
        for group in ("fresh", "pockets", "tight", "wings")
        for tag in ("flights", "pilot")
    ]
    for path in [*original, *(p for p in extra if p.exists())]:
        with np.load(path) as data:
            assert current.isdisjoint(starts(data)), path
