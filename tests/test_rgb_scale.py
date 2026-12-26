"""Frozen ScaleNav Torch action references and physical timing on the common airframe."""

import jax
import numpy as np

from rgb_yopo import scale_tof as st


def test_scale_level_sensors():
    boxes = np.zeros((2, 9), dtype="f")
    boxes[0, :6] = [1.1, 0, 1, 0.1, 1, 1]
    boxes[1, :6] = [0, 2.1, 1, 1, 0.1, 1]
    pos = np.array([0, 0, 1], "f")
    rays = st.RAYS.reshape(4, 8, 8, 3)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1, atol=1e-6)
    assert (rays[0, 0, 0] > 0).all()
    ranges = st.sense(boxes, pos, 0.0)
    np.testing.assert_allclose(ranges[0], 1 / rays[0, :, :, 0], atol=1e-6)
    np.testing.assert_allclose(ranges[3], 2 / rays[3, :, :, 1], atol=1e-6)
    np.testing.assert_array_equal(ranges[1:3], 4)
    np.testing.assert_allclose(st.sense(boxes, pos, np.pi / 2), np.roll(ranges, 1, 0), atol=1e-6)


def test_scale_source_commands():
    # GuardNet.command from scale-nav 39ca598, in the order below. No Torch at runtime.
    ranges = np.random.default_rng(718).uniform(0.05, 4, (4, 4, 8, 8)).astype("f")
    ranges[0] = 4
    point = np.array([[4, 0], [0, 0], [4, 0.5], [2, -1]], "f")
    prev = np.array([[0, 0, 0], [0, 0, 0], [0.05, 0.064, 0.21], [0.05, -0.064, -0.21]], "f")
    expected = {
        st.WEIGHT: [[0.0153172, -0.064, -0.1939371], [-0.0441553, -0.053, -0.23]],
        st.PAIRED: [[0.0682309, 0.064, 0.23], [0.0142855, -0.064, -0.23]],
        st.BC: [[0.1127899, 0.064, 0.186063], [-0.0441553, -0.053, -0.23]],
    }
    command = jax.jit(st.command)
    for path, detours in expected.items():
        actual = command(st.load(path), ranges, point, prev)
        np.testing.assert_allclose(actual, [[0.14, 0, 0], [0, 0, 0], *detours], atol=1e-6)


def test_scale_heading_and_rotor_timing():
    start = np.array([[0, 0, 1.6], [0, 0, 1.6]], "f")
    goal = start + np.array([[4, 0, 0], [0, -4, 0]], "f")
    boxes = np.zeros((2, 1, 9), "f")
    ticks = np.asarray(st.make()(start, goal, boxes, 1.0))
    assert ticks.shape == (2, 150, 17)
    assert np.isfinite(ticks).all()
    np.testing.assert_allclose(ticks[:, :, 2], 1.6, atol=0.01)
    # Direction and distance are measured after real acceleration from hover.
    np.testing.assert_allclose(ticks[:, -1, :2], [[0.3985, 0], [0, -0.3985]], atol=0.003)
    # Even across a policy update, every position must use one integrated velocity tick.
    xyz = np.concatenate((start[:, None], ticks[:, :, :3]), axis=1)
    np.testing.assert_allclose(np.diff(xyz, axis=1), ticks[:, :, 7:10] / 150, atol=1e-6)
