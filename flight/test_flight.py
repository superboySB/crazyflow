"""CPU contract tests for the polygon camera, reference tracker and deployed controller."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from flight import actor, camera, sim
from zuanfeng import physics as ph
from zuanfeng import policy, task, vision


def test_rectangle_matches_original_camera_and_collision() -> None:
    """A rolled four-sided opening must reproduce the original task."""
    key = jax.random.key(17)
    s = task.sample(key, 4, heading_jitter=0.08)
    outline = camera.outlines(s.half, jnp.zeros(4, dtype=int))
    rotation = ph.rotation(s.initial)
    pos = s.initial[:, :3].at[-1, 0].set(0.15)
    rgb = camera.render_led(pos, rotation, s.roll, outline[2], key, outline[3])
    reference = vision.render(pos, rotation, s.roll, s.half, key)
    np.testing.assert_allclose(rgb, reference, atol=2e-6)
    assert rgb[:-1].max() > 0 and rgb[-1].max() == 0

    # Multiple ticks per batch also exercise the time/batch broadcasting.
    states = jnp.stack((s.initial, s.initial.at[:, 0].set(0.0)))
    overlap, margin = camera.boundary(states, s.roll, outline)
    hit, expected = task.geometry(states, s.roll, s.half)
    np.testing.assert_array_equal(overlap, hit)
    np.testing.assert_allclose(margin, expected, atol=1e-7)


def test_variable_polygons_close_once() -> None:
    """Padding must create neither a spurious LED nor a collision constraint."""
    counts = [4, 5, 8]
    rows = []
    for n in counts:
        a = 2 * np.pi * np.arange(n) / n
        pts = np.stack((0.21 * np.cos(a), 0.12 * np.sin(a)), axis=-1)
        rows.append(np.concatenate((pts, np.repeat(pts[:1], 8 - n, axis=0))))
    corners, normals, led, active = sim.polygon_outline(jnp.array(rows), jnp.array(counts))
    np.testing.assert_array_equal(active.sum(axis=1), counts)
    pos = jnp.broadcast_to(jnp.array([-1.1, 0.05, -0.02]), (3, 3))
    rotation = jnp.broadcast_to(jnp.eye(3), (3, 3, 3))
    roll = jnp.zeros(3)
    rgb = camera.render_led(pos, rotation, roll, led, None, active)
    for i, n in enumerate(counts):
        pts = corners[i, :n]
        np.testing.assert_allclose(normals[i, :n], camera.normals(pts), atol=1e-6)
        one = slice(i, i + 1)
        expected = camera.render_led(
            pos[one], rotation[one], roll[one], camera.led_centers(pts)[None], None
        )
        np.testing.assert_allclose(rgb[one], expected, atol=2e-6)
    x = jnp.zeros((3, 17)).at[:, 6].set(1)
    overlap, margin = camera.boundary(x, roll, (corners, normals, led, active))
    assert overlap.all() and (margin > 0).all()


def test_contact_boundary() -> None:
    """Tangency is wall overlap and zero aperture clearance counts as contact."""
    half = jnp.array([[0.13, 0.02], [0.13, 0.019], [0.13, 0.021]])
    outline = camera.outlines(half, jnp.zeros(3, dtype=int))
    x = jnp.zeros((3, 17)).at[:, 6].set(1)
    limit = task.WALL_HALF + task.BOX[0]
    x = x.at[:, 0].set(jnp.array([limit, -limit, limit + 1e-5]))
    overlap, margin = camera.boundary(x, jnp.zeros(3), outline)
    np.testing.assert_array_equal(overlap, [True, True, False])
    np.testing.assert_allclose(margin, [0, -0.001, 0.001], atol=1e-7)


def test_tracker_preview_feedback_and_limits() -> None:
    """Check the three-step angle preview, one-step thrust and world-frame PD signs."""
    q = jnp.zeros((1, 33, 4)).at[..., 3].set(1)
    q = q.at[0, 3].set(jnp.array([jnp.sin(0.1), 0, 0, jnp.cos(0.1)]))
    p = jnp.zeros((1, 33, 3))
    plan = {
        "pos": p.at[0, 0, 0].set(0.05).at[0, 31].set(jnp.array([-1, 1, 1])),
        "vel": p.at[0, 0, 1].set(0.1),
        "quat_xyzw": q,
        "thrust": jnp.zeros((1, 33)).at[0, 1].set(0.6 * ph.MAX_THRUST),
    }
    x = jnp.zeros((1, 17))
    u = sim.track(plan, x, 0)
    np.testing.assert_allclose(u, [[0.2 - 0.7 / 9.81, 1 / 9.81, 0, 0.6]], atol=1e-6)
    np.testing.assert_allclose(sim.track(plan, x, 31), [[-0.87, -0.87, 0, 1]], atol=1e-6)


def _params(pixels: bool) -> dict[str, jax.Array]:
    """Create deterministic weights without requiring a checkpoint or Torch."""
    rng = np.random.default_rng(65)

    def weights(*shape: int) -> jax.Array:
        return jnp.array(rng.normal(0, 0.08, shape), dtype=jnp.float32)

    p = {
        "center": ph.NEUTRAL,
        "scale": jnp.full(4, 0.05),
        "gru.weight_ih_l0": weights(192, 42 if pixels else 10),
        "gru.weight_hh_l0": weights(192, 64),
        "gru.bias_ih_l0": weights(192),
        "gru.bias_hh_l0": weights(192),
    }
    for name, n, m in [
        ("project", 64, 64),
        ("intent.0", 64, 128),
        ("intent.2", 128, 64),
        ("action", 4, 64),
        ("head.net.0", 256, 128),
        ("head.net.4", 128, 128),
        ("head.net.7", 128, 8),
    ]:
        p[name + ".weight"] = weights(m, n)
        p[name + ".bias"] = weights(m)
    for layer in ("head.net.1", "head.net.5"):
        p[layer + ".weight"] = jnp.ones(128)
        p[layer + ".bias"] = jnp.zeros(128)
    if pixels:
        p["image.weight"], p["image.bias"] = weights(32, 960), weights(32)
    return p


@pytest.mark.parametrize("pixels", [False, True])
def test_causal_rgb_actor(pixels: bool) -> None:
    """Streaming and sequence inference agree, including the black frame and reset."""
    params = _params(pixels)
    rgb = jnp.zeros((2, 60, 80, 3)).at[0, 18:27, 25:35, 1:].set(1)
    rp = jnp.array([[0.1, -0.2], [0.1, -0.2]])
    first, state = actor.step(params, rgb, rp, None)
    assert not np.allclose(first[0], first[1])
    black = jnp.zeros_like(rgb)
    second, _ = actor.step(params, black, rp, state)
    reset, _ = actor.step(params, black, rp, None)
    np.testing.assert_allclose(first[1], reset[1], atol=1e-6)
    assert not np.allclose(second, reset)
    inputs = []
    for frame, prev in [(rgb, jnp.broadcast_to(ph.NEUTRAL, (2, 4))), (black, first)]:
        obs = policy._inputs(vision.features(frame), rp, prev)
        if pixels:
            thumb = camera.thumbnail(frame)
            assert thumb.dtype == jnp.uint8 and thumb.shape == (2, 16, 20, 3)
            if not inputs:
                # The first lit column covers half a pooled cell, the next covers it all.
                np.testing.assert_array_equal(thumb[0, 2, 2], [0, 128, 128])
                np.testing.assert_array_equal(thumb[0, 2, 3], [0, 255, 255])
                assert not thumb[1].any()
            obs = jnp.concatenate((obs, thumb.reshape(2, -1) / 255), axis=1)
        inputs.append(obs)
    blind, _ = actor.predict(params, inputs[0], jnp.zeros((2, 64)), "blind")
    np.testing.assert_allclose(blind, reset, atol=1e-6)
    replay = actor.replay(params, jnp.stack(inputs, axis=1))
    np.testing.assert_allclose(replay, jnp.stack((first, second), axis=1), atol=2e-6)


def test_closed_loop_scoring() -> None:
    """Check a clean pass, a collision despite crossing, and a missed opening."""
    half = jnp.broadcast_to(jnp.array([0.15, 0.10]), (3, 2))
    plans = {
        "pos": jnp.array([[[-1, 0, 0]], [[-1, 0.2, 0]], [[-4, 0, 0]]], dtype=jnp.float32),
        "vel": jnp.broadcast_to(jnp.array([2.0, 0, 0]), (3, 1, 3)),
        "vertices": camera.vertices(half, 0),
        "nverts": jnp.full(3, 4),
    }
    # Only reset data is available. A student must not require future teacher states.
    params = {**_params(False), "scale": jnp.zeros(4)}
    rows = sim.fly(params, jax.random.key(51), plans, size=3, mode="student", domain=0.0)
    np.testing.assert_array_equal(rows["passed"], [True, True, False])
    np.testing.assert_array_equal(rows["success"], [True, False, False])
    assert rows["clearance"][0] > 0 and rows["clearance"][1] < 0
    assert rows["valid"].all() and not rows["grounded"].any()
