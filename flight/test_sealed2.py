"""Independent checks of maze topology, static feasibility and diagnostic attribution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gap_jepa import actor

from . import sealed2, sealed2_eval, shapes, sim
from .test_shapes import reference


def test_all_mazes_are_simple_and_have_no_visibility_kernel() -> None:
    """Evaluate the *stored* float32 contours, including bevels, after pose transforms."""
    d = sealed2.gates()
    np.testing.assert_array_equal(np.bincount(d["family"] - 15), np.full(4, 512))
    for count in np.unique(d["nverts"]):
        v = d["vertices"][d["nverts"] == count, :count].astype(np.float64)
        end = np.roll(v, -1, axis=1)
        edges = end - v

        def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        assert (cross(v, end).sum(1) > 0).all()
        assert np.linalg.norm(edges, axis=-1).min() > 0.004
        i, j = np.triu_indices(count, k=2)
        take = j - i < count - 1
        i, j = i[take], j[take]
        a, b = v[:, i], end[:, i]
        c, e = v[:, j], end[:, j]
        intersect = (cross(b - a, c - a) * cross(b - a, e - a) <= 0) & (
            cross(e - c, a - c) * cross(e - c, b - c) <= 0
        )
        overlap = (
            np.maximum(np.minimum(a, b), np.minimum(c, e))
            <= np.minimum(np.maximum(a, b), np.maximum(c, e))
        ).all(-1)
        assert not (overlap & intersect).any()
        # A viewpoint q would satisfy n_i.q <= h_i for every outward normal.
        # The radius bound also handles tiny floating errors in opposite normals.
        radius = np.linalg.norm(v, axis=-1).max(-1)
        normals = np.stack((edges[..., 1], -edges[..., 0]), axis=-1)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        h = (normals * v).sum(-1)
        bound = radius[:, None] * np.linalg.norm(normals[:, i] + normals[:, j], axis=-1)
        assert ((h[:, i] + h[:, j] + bound).min(1) < -0.18).all()


def test_static_witness_and_leds() -> None:
    """A level-pitch, aligned vehicle fits all 2,048 geometric witnesses."""
    d = sealed2.gates()
    p, n, led, mask = sim.polygon_outline(jnp.asarray(d["vertices"]), jnp.asarray(d["nverts"]))
    c, s = np.cos(d["safe_roll"]), np.sin(d["safe_roll"])
    zero = np.zeros_like(c)
    g = np.stack((np.stack((c, -s, zero), -1), np.stack((s, c, zero), -1)), 1) * np.array(
        [0.07, 0.02, 0.07]
    )
    margin = shapes.separation(jnp.asarray(d["safe_center"]), jnp.asarray(g), p, n, mask)
    assert np.isfinite(led).all()
    assert float(margin.min()) > 0.038
    for i, k in enumerate(d["nverts"]):
        assert reference(d["vertices"][i, :k], g[i], d["safe_center"][i])


def test_diagnostics_separate_position_and_attitude() -> None:
    """At constant forward speed, isolate each geometric contact mechanism."""
    v = jnp.array([[-0.15, -0.058], [0.15, -0.058], [0.15, 0.058], [-0.15, 0.058]])
    plans = dict(vertices=jnp.tile(v, (4, 1, 1)), nverts=jnp.full((4,), 4))
    states = jnp.zeros((192, 4, 17))
    q = jnp.array([0.0, 0.0, 1.0, 1.0]) * jnp.pi / 4
    states = states.at[..., 0].set(jnp.linspace(-1.6, 0.95, 192)[:, None])
    states = states.at[..., 3].set(jnp.sin(q)).at[..., 6].set(jnp.cos(q))
    states = states.at[..., 2].set(jnp.array([0.0, 0.12, 0.0, 0.12]))
    flags = sealed2_eval.diagnose(states, plans, jnp.zeros((4, 2)), jnp.zeros(4))
    np.testing.assert_array_equal(flags["centered_hit"], [False, False, True, True])
    np.testing.assert_array_equal(flags["aligned_hit"], [False, True, False, True])


def test_hidden_witness_cannot_change_flight() -> None:
    """Moving diagnostic-only annotations changes measured errors, never a rollout."""
    plans = sealed2.gates(n=8, seed=4411)
    compact = {k: jnp.asarray(plans[k]) for k in ("pos", "vel", "vertices", "nverts")}
    p = actor.load("flight/results/gc-rgb-nohist-long/bc-61.npz")
    key = jax.random.key(1127)

    @jax.jit
    def probe(center: jax.Array) -> dict:
        result = shapes.fly(p, key, compact, size=8, mode="gap", record_states=True)
        result.update(sealed2_eval.diagnose(result["states"], compact, center, jnp.zeros(8)))
        return result

    a = probe(jnp.asarray(plans["safe_center"]))
    b = probe(jnp.full((8, 2), 0.95))
    np.testing.assert_array_equal(a["states"], b["states"])
    np.testing.assert_array_equal(a["success"], b["success"])
    assert np.any(a["normal_error"] != b["normal_error"])


def test_invalid_topology_is_rejected() -> None:
    """Refuse a ring boundary with an inaccessible internal island."""
    ring = list(sealed2._TEMPLATES[0])
    ring[7] = "###########"
    with pytest.raises(ValueError):
        sealed2.outline(tuple(ring))
