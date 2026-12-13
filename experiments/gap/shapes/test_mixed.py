"""Parity between the padded mixed-shape training batch and each unpadded evaluator."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from experiments.gap.shapes import geometry as geo
from experiments.gap.shapes import mixed
from zuanfeng import physics, task, vision

EDGES = (4, 6, 8, 4, 16, 10)


@pytest.fixture(scope="module")
def batch() -> tuple:
    """Interleave all shapes, signs, dimensions and camera distances in the same batch."""
    rng = np.random.default_rng(39281)
    kinds = np.concatenate([rng.permutation(len(EDGES)) for _ in range(4)])
    b = len(kinds)
    roll = rng.uniform(65, 70, b) * np.repeat([1, -1, 1, -1], len(EDGES))
    half = (
        np.stack([rng.uniform(0.97, 1.03, b) * task.WIDTH, rng.uniform(0.0535, 0.0555, b)], -1) / 2
    )
    x = np.zeros((b, 17))
    x[:, 0] = np.repeat([-0.51, -0.18, -0.079, 0.04], len(EDGES))
    x[:, 1:3] = rng.uniform(-0.009, 0.009, (b, 2))
    angles = rng.normal(0, 1.3, (b, 3))
    angles[:, 0] += roll
    x[:, 3:7] = Rotation.from_euler("xyz", angles, degrees=True).as_quat()
    return tuple(map(jnp.asarray, (x, np.deg2rad(roll), half, kinds)))


def test_outlines(batch: tuple) -> None:
    """The last active segment must return to the first vertex, including its LED offset."""
    _, _, half, kinds = batch
    v, n, led, active = jax.jit(mixed.outlines)(half, kinds)
    assert active.dtype == jnp.bool_ and active.shape == (len(half), max(EDGES))
    np.testing.assert_array_equal(active, np.arange(max(EDGES)) < np.asarray(EDGES)[kinds, None])
    for shape, count in enumerate(EDGES):
        take = kinds == shape
        p = geo.vertices(half[take], shape)
        # Normalizing the short stadium chords magnifies float32 rounding in the JIT.
        for padded, expected, tol in zip(
            (v, n, led), (p, geo.normals(p), geo.led_centers(p)), (2e-7, 1e-6, 2e-7), strict=True
        ):
            actual = padded[take]
            np.testing.assert_allclose(actual[:, :count], expected, atol=tol)
            np.testing.assert_array_equal(jnp.roll(actual, -1, axis=1)[:, count - 1], actual[:, 0])


def test_boundary(batch: tuple) -> None:
    """Move from outside to aligned overlap, then to a collision and past the gate."""
    x, roll, half, kinds = batch
    aligned = jnp.zeros_like(x).at[:, 3].set(jnp.sin(roll / 2)).at[:, 6].set(jnp.cos(roll / 2))
    shifted = aligned.at[:, 1].set(-0.011 * jnp.sin(roll)).at[:, 2].set(0.011 * jnp.cos(roll))
    states = jnp.stack((x.at[:, 0].set(-0.32), aligned, shifted, x, x.at[:, 0].set(0.30)))
    outline = mixed.outlines(half, kinds)
    overlap, clearance = jax.jit(mixed.boundary)(states, roll, outline)
    assert not overlap[0].any() and not overlap[-1].any() and overlap[1:3].all()
    assert (clearance[1] > 0).all() and (clearance[2] < 0).all()
    for shape in range(len(EDGES)):
        take = kinds == shape
        ok, m = geo.geometry(states[:, take], roll[take], half[take], shape)
        np.testing.assert_array_equal(overlap[:, take], ok)
        np.testing.assert_allclose(clearance[:, take], m, atol=1e-7)
    # Repeating the first edge alone conceals a missing mask. Make inactive edges impossible.
    v, n, led, active = outline
    invalid = jnp.where(active[..., None], v, -10 * n)
    _, masked = mixed.boundary(x, roll, (invalid, n, led, active))
    np.testing.assert_allclose(masked, clearance[3], atol=1e-7)


def camera(
    x: jax.Array, roll: jax.Array, half: jax.Array, kinds: jax.Array, key: jax.Array | None
) -> jax.Array:
    """Run the actual image path used in mixed.record."""
    _, _, led, active = mixed.outlines(half, kinds)
    return geo.render_led(x[:, :3], physics.rotation(x), roll, led, key, active)


@pytest.mark.parametrize("exposure", [False, True])
def test_camera(batch: tuple, exposure: bool) -> None:
    """Compare both RGB and policy features without changing random exposure indices."""
    x, roll, half, kinds = batch
    key = jax.random.key(713) if exposure else None
    actual = jax.jit(camera)(x, roll, half, kinds, key)
    assert actual.shape == (len(x), 60, 80, 3)
    assert (actual[:18].max((1, 2, 3)) > 0.1).all() and not actual[18:].any()
    for shape in range(len(EDGES)):
        # Keep the full batch because vision.render samples one exposure per batch index.
        take = kinds == shape
        ref = geo.render(x[:, :3], physics.rotation(x), roll, half, key, shape)[take]
        np.testing.assert_allclose(actual[take], ref, atol=2e-5)
        np.testing.assert_allclose(vision.features(actual[take]), vision.features(ref), atol=4e-6)


def test_gradients(batch: tuple) -> None:
    """Check that padding preserves the BPTT gradients at nonsymmetric poses."""
    x, roll, half, kinds = batch

    def packed(state: jax.Array, r: jax.Array, h: jax.Array, k: jax.Array) -> jax.Array:
        rgb = camera(state, r, h, k, None)
        _, margin = mixed.boundary(state, r, mixed.outlines(h, k))
        return jnp.square(vision.features(rgb)).sum() + 100 * margin.sum()

    def single(state: jax.Array, r: jax.Array, h: jax.Array, shape: int) -> jax.Array:
        rgb = geo.render(state[:, :3], physics.rotation(state), r, h, None, shape)
        _, margin = geo.geometry(state, r, h, shape)
        return jnp.square(vision.features(rgb)).sum() + 100 * margin.sum()

    actual = jax.jit(jax.grad(packed))(x, roll, half, kinds)
    assert jnp.isfinite(actual).all()
    grad = jax.jit(jax.grad(single), static_argnums=3)
    for shape in range(len(EDGES)):
        take = kinds == shape
        expected = grad(x[take], roll[take], half[take], shape)
        np.testing.assert_allclose(actual[take], expected, rtol=2e-4, atol=2e-3)
