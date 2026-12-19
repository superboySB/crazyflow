"""Geometry and dynamics regression tests for irregular apertures."""

from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import ConvexHull

from . import camera, cem, sealed, shapes, shapes_data, sim


def test_reflex_notch_and_contact() -> None:
    """A narrow recess between the four corners must still register as a collision."""
    poly = jnp.array(
        [
            [-1.0, -1.0],
            [1.0, -1.0],
            [1.0, 1.0],
            [0.20, 1.0],
            [0.20, 0.02],
            [0.10, 0.02],
            [0.10, 1.0],
            [-1.0, 1.0],
        ]
    )
    v, n, _, active = sim.polygon_outline(poly[None], jnp.array([8]))
    shadow = jnp.array([[0.3, 0.0, 0.0], [0.0, 0.1, 0.0]])
    points = jnp.array(
        [[0.0, 0.0], [0.0, -0.1], [0.15, 0.3], [-0.7, 0.5], [1.5, 0.0], [-0.35, 0.55]]
    )
    margin = shapes.separation(points, shadow, v, n, active)
    np.testing.assert_array_equal(margin > 0, [False, True, False, False, False, True])
    assert abs(float(margin[3])) < 1.0e-6


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the signed planar cross product without numpy.cross on 2D arrays."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def reference(v: np.ndarray, g: np.ndarray, center: np.ndarray) -> bool:
    """Independent convex hull, vertex winding and proper segment-intersection oracle."""
    corners = center + np.array(list(product([-1.0, 1.0], repeat=3))) @ g.T
    box = corners[ConvexHull(corners).vertices]
    r = v[None] - box[:, None]
    q = np.roll(r, -1, axis=1)
    winding = np.arctan2(cross(r, q), (r * q).sum(-1)).sum(1)
    if not np.all(abs(winding) > np.pi):
        return False
    a, b = box[:, None], np.roll(box, -1, axis=0)[:, None]
    c, d = v[None], np.roll(v, -1, axis=0)[None]
    e = cross(b - a, c - a) * cross(b - a, d - a) < 0
    f = cross(d - c, a - c) * cross(d - c, b - c) < 0
    return not (e & f).any()


def test_against_independent_hull_and_winding() -> None:
    """Randomly projected boxes in all six families match an independent oracle."""
    rng = np.random.default_rng(713)
    count = 1200
    core = np.array([[-0.19, -0.115], [0.19, -0.115], [0.19, 0.115], [-0.19, 0.115]])
    polys = [shapes_data.polygon(core, i % 6, rng) for i in range(count)]
    v = np.stack([np.concatenate((p, np.repeat(p[:1], 24 - len(p), axis=0))) for p in polys])
    sizes = np.array(list(map(len, polys)))
    g = rng.uniform(-0.052, 0.052, (count, 2, 3))
    centers = rng.uniform([-0.25, -0.17], [0.25, 0.17], (count, 2))
    expected = [reference(p, t, c) for p, t, c in zip(polys, g, centers, strict=True)]
    p, n, _, active = sim.polygon_outline(jnp.asarray(v), jnp.asarray(sizes))
    got = shapes.separation(jnp.asarray(centers), jnp.asarray(g), p, n, active)
    assert 100 < sum(expected) < count - 100
    np.testing.assert_array_equal(got > 0, expected)


def test_convex_agrees_with_original_halfplanes() -> None:
    """Random poses and six convex shapes retain the original half-plane decision."""
    b = 512
    key = jax.random.key(4505)
    rots = jax.random.normal(key, (b, 4))
    roll = jnp.linspace(-1.0, 1.0, b)
    xyz = jax.random.uniform(jax.random.fold_in(key, 2), (b, 3), minval=-0.16, maxval=0.16)
    x = jnp.concatenate((xyz, rots), -1)
    outline = camera.outlines(jnp.tile(jnp.array([[0.18, 0.12]]), (b, 1)), jnp.arange(b) % 6)
    a, m = camera.boundary(x, roll, outline)
    b, d = shapes.boundary(x, roll, outline)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(m > 0, d > 0)


def test_action_response_is_causal() -> None:
    """Changing an action halfway through a causal trajectory cannot change the past."""
    p = {"center": jnp.zeros(3), "pos_scale": jnp.ones(3), "response": jnp.triu(jnp.ones((12, 12)))}
    u = jnp.zeros((1, 2, 4, 3)).at[0, 1, 2:, :].set(1.0)
    pred = cem.trajectory(p, jnp.zeros((1, 4, 3)), u)
    np.testing.assert_array_equal(pred[:, 0, :2], pred[:, 1, :2])
    assert jnp.any(pred[:, 0, 2:] != pred[:, 1, 2:])


def test_replay_and_teacher_recording_agree() -> None:
    """Scoring recorded pixels must not perturb controller dynamics or seed pairing."""
    n = 2
    plans = sim.load_plans("trajectory/data/pilot.npz", n)
    plans = jax.tree.map(jnp.asarray, plans)
    key = jax.random.key(402)
    demo = shapes.fly(None, key, plans, size=n, mode="demo")
    teacher = shapes.fly(None, key, plans, size=n, mode="teacher")
    assert demo["thumb"].shape == (n, 32, 16, 20, 3)
    assert demo["x"].shape == (n, 32, 14)
    assert np.any(demo["thumb"])
    for k, x in teacher.items():
        np.testing.assert_allclose(demo[k], x, atol=3e-6, rtol=1e-6)


def test_sealed_clearance() -> None:
    """Every independent opening must permit an aligned pass and render finite LEDs."""
    plans = sealed.gates()
    np.testing.assert_array_equal(np.bincount(plans["family"] - 11), np.full(4, 512))
    v, n, led, active = sim.polygon_outline(
        jnp.asarray(plans["vertices"]), jnp.asarray(plans["nverts"])
    )
    assert np.isfinite(np.asarray(led)).all()
    roll = plans["safe_roll"]
    c, s = jnp.cos(roll), jnp.sin(roll)
    zeros = jnp.zeros_like(c)
    g = jnp.stack((jnp.stack((c, -s, zeros), -1), jnp.stack((s, c, zeros), -1)), 1) * jnp.array(
        [0.07, 0.02, 0.07]
    )
    margin = shapes.separation(jnp.asarray(plans["safe_center"]), g, v, n, active)
    assert float(margin.min()) >= 0.038


def test_starts_do_not_overlap() -> None:
    """Compare six physical start coordinates across the three GCOPTER splits."""
    seen = set()
    for name, n in (("flights", 8192), ("pilot", 1024), ("test", 2048)):
        with np.load(f"trajectory/data/{name}.npz") as plans:
            start = np.concatenate([plans[k][:, 0] for k in ("pos", "vel")], axis=1)
        cases = set(map(tuple, start.round(5)))
        assert len(cases) == n
        assert cases.isdisjoint(seen)
        seen.update(cases)
