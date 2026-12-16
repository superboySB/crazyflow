"""Synthetic geometry in the native Y-up frame. No renderer or navmesh required."""

from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.tof import BODY_RAYS, FOV_DEG, MAX_RANGE_M, ToFSensor


def sensor_at(points, logits=5.0, scales=0.003):
    n = len(points)
    return ToFSensor(
        SimpleNamespace(
            splats=SimpleNamespace(
                means=np.asarray(points).reshape(n, 3),
                logit_opacities=np.broadcast_to(logits, (n,)),
                log_scales=np.log(np.broadcast_to(scales, (n, 3))),
                quats=np.tile([1, 0, 0, 0], (n, 1)),
            )
        )
    )


def plane(distance, axis=0):
    u, v = np.meshgrid(np.arange(-1.3, 1.31, 0.02), np.arange(-1.3, 1.31, 0.02))
    xyz = np.column_stack((np.full(u.size, distance), u.ravel(), v.ravel()))
    if axis == 2:
        return xyz[:, ::-1]
    return xyz


def test_zone_centers_and_diagonal():
    assert BODY_RAYS.shape == (4, 8, 8, 3)
    np.testing.assert_allclose(np.linalg.norm(BODY_RAYS, axis=-1), 1, atol=1e-6)
    edge = np.tan(np.deg2rad(FOV_DEG / 2))
    assert 2 * np.rad2deg(np.arctan(np.sqrt(2) * edge)) == pytest.approx(65)
    ray = BODY_RAYS[0, 0, 0]
    np.testing.assert_allclose(ray[1:] / ray[0], [edge * 7 / 8] * 2, rtol=1e-6)


@pytest.mark.parametrize("quarter_turn", [0, 1, -1, 2])
def test_ranges_across_yaw_and_offset_floor(quarter_turn):
    distances = np.array([1.5, 1.9, 2.25, 2.8])
    points = np.vstack([plane(1.5), plane(1.9, 2), plane(-2.25), plane(-2.8, 2)])
    # Shift the entire room. Native Y is up, +Z corresponds to Crazyflow -Y.
    sensor = sensor_at(points + [2, 4, 3])
    ranges = sensor.sense([2, -3, 4, quarter_turn * np.pi / 2])
    assert ranges.shape == (4, 8, 8) and ranges.dtype == np.float32
    radial = np.roll(distances, quarter_turn)[:, None, None] / BODY_RAYS[0, :, :, 0]
    np.testing.assert_allclose(ranges, radial, atol=0.055)


def test_opening_at_top_left_and_nearest_return():
    front = plane(1.25)
    # Facing native +X, left is -Z and up is +Y.
    front = front[(front[:, 1] < 0) | (front[:, 2] > 0)]
    sensor = sensor_at(np.vstack([plane(2.5), front]))
    result = sensor.sense(np.zeros(4))
    assert np.all(result[1:] == MAX_RANGE_M)
    expected = np.full((8, 8), 1.25)
    expected[:4, :4] = 2.5
    np.testing.assert_allclose(result[0] * BODY_RAYS[0, :, :, 0], expected, atol=0.05)


def test_transparency_range_limit_and_out_of_bounds():
    near, far = plane(0.5), plane(4.1)
    sensor = sensor_at(np.vstack([near, far]), np.repeat([-10.0, 8.0], [len(near), len(far)]))
    assert np.all(sensor.sense(np.zeros(4)) == 4.0)
    assert np.all(sensor.sense([30, 0, 0, np.pi]) == 4.0)
    assert np.all(sensor_at([]).sense(np.zeros(4)) == 4.0)
    with pytest.raises(ValueError):
        sensor.sense([0, 0, np.nan, 0])


def test_large_splat_tangent_support_fills_a_gap():
    sparse = [[1.04, 0, 0]]
    assert np.all(sensor_at(sparse).sense(np.zeros(4)) == 4.0)
    wide = sensor_at(sparse, scales=[0.002, 0.1, 0.1])
    np.testing.assert_allclose(wide.sense(np.zeros(4))[0, 3:5, 3:5], 1.04, atol=0.05)
