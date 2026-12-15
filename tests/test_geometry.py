"""Coordinate, optical-center and sensor-mount regression tests."""

import numpy as np
import pytest

from scale_nav.geometry import (
    H_TO_CF,
    advance,
    benchmark_camera,
    camera_at,
    demo_camera,
    focal_length,
    habitat_poses,
    realized,
    to_habitat,
    vertical_fov,
    wrap,
)


def test_axes_quat_order_and_inverse():
    np.testing.assert_array_equal(H_TO_CF.T @ H_TO_CF, np.eye(3))
    assert np.linalg.det(H_TO_CF) == pytest.approx(1)
    xyz = np.array([[2.3, 0.6, -1.7], [-4, 2, 3], [0, 1, -6]])
    yaw = np.array([0.0, 0.8 * np.pi, -0.9 * np.pi])
    q = np.stack((np.cos(yaw / 2), yaw * 0, np.sin(yaw / 2), yaw * 0), axis=1)
    poses = habitat_poses(xyz, -q)
    np.testing.assert_allclose(poses[0], [2.3, 1.7, 0.6, np.pi / 2])
    recovered, angle = to_habitat(poses)
    np.testing.assert_allclose(recovered, xyz, atol=1e-10)
    np.testing.assert_allclose(wrap(angle - yaw), 0, atol=1e-10)


def test_forward_right_and_clockwise_in_habitat():
    start = habitat_poses([3, 0.5, -2], [1, 0, 0, 0])
    action = [0.12, 0.015, 0.07]
    end = advance(start, action)
    xyz, yaw = to_habitat(end)
    np.testing.assert_allclose(xyz, [3.015, 0.5, -2.12])
    assert yaw == pytest.approx(-0.07)
    np.testing.assert_allclose(realized(start, end), action)


def test_stabilized_yaw_rotates_both_optical_axis_and_offset():
    pitch = 0.1
    quat = [np.cos(pitch / 2), -np.sin(pitch / 2), 0, 0]
    start = habitat_poses([0, 0.5, 0], quat)
    right = advance(start, [0, 0, np.pi / 2])
    center, rotation = camera_at(right, start, quat, 0.35)
    np.testing.assert_allclose(center, [0.35, 0.5, 0], atol=1e-8)
    np.testing.assert_allclose(-rotation[:, 2], [np.cos(pitch), -np.sin(pitch), 0], atol=1e-8)


@pytest.mark.parametrize("legacy", [False, True])
def test_demo_camera_recovers_motion_from_reset_only(legacy):
    from scipy.spatial.transform import Rotation

    # Include a large change of yaw and cross the ±pi discontinuity.
    yaw = np.array([170, 182, 239, 270, 371])
    tilt = Rotation.from_euler("x", -2.0, degrees=True)
    roll = Rotation.from_euler("z", 0.9, degrees=True)
    heading = Rotation.from_euler("y", yaw[:, None], degrees=True)
    expected = (tilt * roll * heading) if legacy else (tilt * heading * roll)
    quats = expected.as_quat(scalar_first=True)
    positions = np.array([[0.1 * i, 0.5, 1.0 + i] for i in range(len(yaw))])
    poses = habitat_poses(positions, quats)
    for i, pose in enumerate(poses):
        center, rotation = demo_camera(pose, poses[0], quats[0], 0.35, legacy)
        matrix = expected[i].as_matrix()
        axis = -matrix[:, 2] * [1, 0, 1]
        arm = 0.7 if legacy else 0.35
        np.testing.assert_allclose(rotation, matrix, atol=1e-10)
        np.testing.assert_allclose(center, positions[i] + arm * axis / np.linalg.norm(axis))


def test_habitatgs_sensor_uses_recorded_reset_then_scan2d_rotation_order():
    # Compare the same physical pose on reset and on a subsequent step.
    # At +90 degrees yaw, Scan2D's world-X pitch leaves the -X optical axis unchanged.
    s = np.sqrt(0.5)
    pose = habitat_poses([1, 0.5, 3], [s, 0, s, 0])
    pitch = np.deg2rad(10)
    reset, r0 = benchmark_camera(pose, 10, 0.35, [s, 0, s, 0])
    center, rotation = benchmark_camera(pose, 10, 0.35)
    local = [0, 0.35 * np.sin(pitch), -0.35 * np.cos(pitch)]
    np.testing.assert_allclose(reset, [1 + local[2], 0.5 + local[1], 3], atol=1e-8)
    np.testing.assert_allclose(r0[:, 1], [0, 1, 0], atol=1e-8)
    np.testing.assert_allclose(-rotation[:, 2], [-1, 0, 0], atol=1e-8)
    np.testing.assert_allclose(rotation[:, 1], [0, np.cos(pitch), -np.sin(pitch)], atol=1e-8)
    np.testing.assert_allclose(center, [1, 0.5, 3] + rotation @ local, atol=1e-8)


def test_aspect_ratio_and_fov_units():
    assert focal_length(512, 90) == pytest.approx(256)
    assert vertical_fov(512, 288, 90) == pytest.approx(58.71550708558)
    for bad in (0, -90, 180, np.nan):
        with pytest.raises(ValueError):
            focal_length(512, bad)


def test_projection_rejects_origin_shift_and_checks_mujoco_mount():
    pytest.importorskip("splax")
    from scripts.check_camera import compiled_fpv, measure

    reference = np.array([[1, 2, 3]], float), np.eye(3)[None]
    shifted = reference[0] + [0.03, 0, 0], reference[1]
    info = measure(reference, shifted, [90])
    assert info["poses_over_2px"] == 1
    assert info["max_px"] == pytest.approx(256 * 0.03 / 0.75, abs=1e-4)
    model = compiled_fpv(reference, [90])
    np.testing.assert_allclose(model["pos_body_m"], [0.03, 0, 0])
    assert model["native_vfov_deg"] == 70
    assert model["max_px"] < 0.01
