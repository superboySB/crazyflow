"""MuJoCo distance and camera checks independent of the trained policy."""

import os

import numpy as np
import pytest

from crazyflow.yopo.mujoco_scene import Scene

GOAL = np.array([1.0, 0.0, 1.5])
FRONT = np.array([[4.0, 0.0, 2.0, 0.5, 1.0, 2.0]])


def test_signed_center_distance_and_envelope() -> None:
    scene = Scene(FRONT, GOAL)
    # Check the signed distance of the center, including edges and corners.
    for pos, expected in (
        ((0.0, 0.0, 1.0), 1.0),  # floor
        ((0.0, 0.0, 0.322), 0.322),
        ((0.0, 0.0, -0.08), -0.08),
        ((3.1, 0.0, 1.0), 0.4),
        ((3.2, 0.0, 1.0), 0.3),
        ((3.5, 0.0, 1.0), 0.0),
        ((3.9, 0.0, 1.0), -0.4),
        ((3.2, 1.4, 1.0), 0.5),
    ):
        center, envelope, clearance = scene.update(np.asarray(pos), np.eye(3))
        assert clearance == pytest.approx(expected)
        assert center == (expected <= 0)
        assert envelope == (expected <= 0.322)
    # Kinematic only, no rigid-body state or mass identification needed.
    assert scene.model.nq == 0
    assert scene.model.geom("envelope").size[0] == pytest.approx(0.322)


def test_axial_depth_and_pose() -> None:
    scene = Scene(FRONT, GOAL)
    scene.update(GOAL, np.eye(3))
    depth = scene.depth()
    assert depth.shape == (90, 160)
    assert depth.dtype == np.float32
    np.testing.assert_allclose(depth[45, 55:105], 2.5)  # off-axis also axial depth
    assert depth[45, 2] == 20.0
    # Positive body yaw turns the camera away from the pillar.
    yaw = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    scene.update(GOAL, yaw)
    turned = scene.depth()
    assert turned[45, 80] == 20.0
    assert turned[85, 80] == 3.0
    assert depth[45, 80] == 2.5  # no aliasing across calls


def test_visual_markers_are_excluded_from_depth() -> None:
    scene = Scene(np.empty((0, 6)), GOAL)
    scene.update(np.array([0.0, 0.0, 1.5]), np.eye(3))
    scene.set_plan(np.array([[0.0, 0.0, 1.5], [2.0, 0.0, 1.5]]))
    depth = scene.depth()
    np.testing.assert_array_equal(depth[:46], 20.0)
    assert depth[65, 80] == 6.0


@pytest.mark.render
def test_render() -> None:
    scene = Scene(FRONT, GOAL)
    try:
        scene.update(np.array([0.0, 0.0, 1.5]), np.eye(3))
        scene.set_plan(np.array([[0.0, 0.0, 1.5], [2.0, 0.0, 1.5]]))
        rgb = scene.rgb()
        assert rgb.shape == (540, 960, 3)
        assert rgb.dtype == np.uint8
        assert rgb.std() > 10
    finally:
        scene.close()


@pytest.mark.render
@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="requires X11 or Xvfb")
def test_passive_gui() -> None:
    scene = Scene(FRONT, GOAL)
    try:
        scene.update(GOAL, np.eye(3))
        scene.show()
        assert scene.running
        scene.depth()
        scene.sync()
        scene._on_key(32)
        scene._on_key(ord("C"))
        assert scene.paused and scene.overview
        scene.sync()
        scene._on_key(259)
        assert scene.reset_requested
        scene.reset()
        assert not scene.paused and not scene.reset_requested
        scene.sync()
    finally:
        scene.close()
    assert not scene.running
