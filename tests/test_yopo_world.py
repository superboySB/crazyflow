"""Small, CPU-friendly geometry checks for the JAX YOPO data path."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from crazyflow.yopo import collect, world

SIM = Path(__file__).resolve().parents[1] / "sim2sim/yopo/upstream/Simulator/src"
CONFIG = yaml.safe_load((SIM / "config/config.yaml").read_text())


def test_voxel_edt_against_scipy() -> None:
    # Non-cubic dimensions exercise axis moves and incomplete tiles.
    rng = np.random.default_rng(173)
    mask = rng.uniform(size=(13, 21, 34)) > 0.975
    mask[:5, :, :] = False
    np.testing.assert_allclose(jax.jit(world.edt)(mask), distance_transform_edt(~mask), atol=1e-6)


def test_signed_field_occupied_free_and_sky_padding() -> None:
    grid = np.zeros((26, 24, 20), dtype=bool)
    grid[:, :, 0] = True
    grid[3:15, 5:19, 5:17] = True
    grid[24, 12, 19] = True
    assert world.RES == CONFIG["resolution"] == 0.1
    assert world.VOXEL == 0.2
    coarse = np.zeros((13, 12, 10 + 1 + 30), bool)
    occupied = np.argwhere(grid) // 2 + [0, 0, 1]
    coarse[tuple(occupied.T)] = True
    expected = 0.2 * (distance_transform_edt(~coarse) - distance_transform_edt(coarse))
    actual = np.asarray(world.build_esdf(grid))
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    assert actual.min() < -0.4 and actual.max() > 5.9


def test_trilinear_interpolation_and_gradient() -> None:
    # Affine fields are reproduced exactly, including the spatial derivative.
    i, j, k = np.indices((21, 22, 23), dtype=np.float32)
    field = (0.4 * i - 0.8 * j + 0.6 * k) * world.VOXEL
    maps = jnp.asarray(np.stack((field, field + 1)))
    ids = jnp.array([1, 0])
    local = np.array([[[1.32, 1.55, 1.79]], [[1.11, 2.74, 2.95]]], np.float32)
    points = local + np.asarray(world.SDF_ORIGIN, np.float32)
    result = world.query_esdf(maps, ids, points)
    slope = np.array([0.4, -0.8, 0.6])
    np.testing.assert_allclose(result, local @ slope + [[1], [0]], atol=4e-6)
    grad = jax.grad(lambda p: world.query_esdf(maps, ids, p).sum())(points)
    np.testing.assert_allclose(grad, np.broadcast_to(slope, local.shape), atol=3e-6)


def _native_depth(
    grid: np.ndarray, pos: np.ndarray, rot: np.ndarray, row: np.ndarray, col: np.ndarray
) -> np.ndarray:
    """NumPy oracle for sensor_simulator.cu on fixed voxels, evaluated at selected pixels."""
    c = CONFIG["camera"]
    # Nearest-neighbour resize from the native image to the policy image.
    v = np.floor(row * c["image_height"] / 96)
    rays = np.stack([np.ones_like(v), (c["cx"] - col) / c["fx"], (c["cy"] - v) / c["fy"]], -1)
    step = CONFIG["resolution"] / 2
    distance = step * np.arange(1, round(c["max_depth_dist"] / step) + 1)
    samples = pos + (distance[:, None, None] * rays[None]) @ rot.T
    voxels = np.floor((samples - world.ORIGIN) / CONFIG["resolution"]).astype(int)
    x, y, z = np.moveaxis(voxels, -1, 0).copy()
    for indices, size in [(x, grid.shape[0]), (y, grid.shape[1])]:
        indices %= (2 * size) - 2
        indices[indices >= size] = 2 * size - 2 - indices[indices >= size]
    hit = (z <= 0) | ((z < grid.shape[2]) & grid[x, y, np.clip(z, 0, grid.shape[2] - 1)])
    first = voxels[hit.argmax(axis=0), np.arange(len(row))]
    # Mirror only the query, retaining the original centre for the optical-axis depth.
    centres = world.ORIGIN + (first + 0.5) * CONFIG["resolution"]
    forward = ((centres - pos) @ rot)[:, 0]
    limit = c["max_depth_dist"]
    return np.where(hit.any(axis=0), np.clip(forward, 0, limit), limit)


def test_camera_first_hit_projection_and_uint16() -> None:
    grid = np.zeros((42, 48, 34), bool)
    grid[22, :, 1:20] = True
    grid[7:12, :29, 12:25] = True
    grid[:, 4, 3:26] = True
    # First camera looks at a flat wall. Second looks past the mirror boundary.
    # The tilted third camera also sees the floor and the sky above the grid.
    cells = np.array(
        [[15.2139, 25.1113, 13.4106], [39.8133, 31.221, 11.1366], [2.17, 12.14, 27.32]]
    )
    pos = (world.ORIGIN + cells * CONFIG["resolution"]).astype("f")
    angles = np.deg2rad([[0, 0, 0], [0, 0, 0], [17, -4, -162]]).astype("f")
    rot = Rotation.from_euler("xyz", angles).as_matrix()
    actual_rot = world.rotation(angles)
    np.testing.assert_allclose(actual_rot, rot, atol=1e-6)
    encoded = np.asarray(collect.images(grid, pos, actual_rot))
    assert encoded.shape == (3, 96, 160) and encoded.dtype == np.uint16
    row, col = np.meshgrid([0, 1, 14, 32, 47, 48, 61, 84, 95], [0, 18, 42, 80, 99, 146, 159])
    row, col = row.ravel(), col.ravel()
    expected = np.stack([_native_depth(grid, p, r, row, col) for p, r in zip(pos, rot)])
    expected_code = np.rint(expected * 65535 / 20)
    np.testing.assert_allclose(encoded[:, row, col], expected_code, rtol=0, atol=1)
    assert np.all(encoded[0, 48] == encoded[0, 48, 80])
    assert np.max(encoded) == 65535


def test_pose_sampling_obstacle_exclusion() -> None:
    grid = np.zeros((570, 570, 48), bool)
    grid[:, :, 0] = True
    grid[339:346] = True
    count = 512
    poses = jax.jit(world.sample_pose, static_argnums=2)
    pos, rot, valid = poses(jax.random.key(4), grid, count)
    assert int(valid) >= count
    pos = np.asarray(pos)
    assert np.max(np.abs(pos[:, :2])) <= CONFIG["x_range"] / 2
    assert np.all((pos[:, 2] >= CONFIG["z_range"][0]) & (pos[:, 2] < CONFIG["z_range"][1]))
    cell = (pos - np.asarray(world.ORIGIN)) / world.RES - 0.5
    for axis, lo, hi in ((0, 339, 345), (2, 0, 0)):
        nearest = np.rint(cell)
        nearest[:, axis] = np.clip(nearest[:, axis], lo, hi)
        distance = np.linalg.norm(cell - nearest, axis=1) * world.RES
        assert np.min(distance) >= CONFIG["safe_dist"] - 1e-5
    np.testing.assert_allclose(np.linalg.det(np.asarray(rot)), 1, atol=1e-6)


def test_collection_rejects_inconsistent_resume(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="divisible"):
        collect.collect(tmp_path, seed=1, maps=2, frames=7, batch=4)
    (tmp_path / "collection.json").write_text('{"seed": 5, "maps": 2, "frames": 8, "batch": 4}')
    with pytest.raises(ValueError, match="Different collection"):
        collect.collect(tmp_path, seed=1, maps=2, frames=8, batch=4)
