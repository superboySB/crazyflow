"""Independent optical, geometry and file-format checks at the planner resolution."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rgb_yopo import splat, world

ORIGIN = jnp.zeros(3)
IDENTITY = jnp.eye(3)
CAMERA = jax.jit(splat.render)


def _cloud(depth, alpha, rgb):
    depth = np.asarray(depth, np.float32)
    n = len(depth)
    # Exact centre of pixel (u=39, v=23) using the FLU pinhole convention.
    means = depth[:, None] * np.array([[1, 0.5 / 40, 0.5 / 40]], np.float32)
    cov = np.broadcast_to(np.diag([0.0001, 0.0225, 0.0004]).astype("f"), (n, 3, 3))
    return splat.Splats(
        means,
        cov,
        np.asarray(rgb, "f"),
        np.asarray(alpha, "f"),
        np.empty((n, 0, 3), "f"),
        np.float32(0.0),
    )


def test_alpha_order_occlusion_camera_axes_and_expected_depth():
    # Blue and green are beyond sensor range and behind the camera, respectively.
    cloud = _cloud([5, 14, 2, -1], [0.5, 1, 0.75, 1], [[1, 0, 0], [0, 0, 1], [1, 1, 0], [0, 1, 0]])
    rgb, depth = CAMERA(cloud, ORIGIN, IDENTITY)
    expected = np.array([0.875, 0.75, 0]) + 0.125 * np.array(world.SKY)
    np.testing.assert_allclose(rgb[23, 39], expected, atol=1e-6)
    np.testing.assert_allclose(depth[23, 39], (0.75 * 2 + 0.125 * 5) / 0.875)
    # Horizontal spread is much larger. Low coverage reports no return.
    assert depth[23, 38] < world.FAR == depth[22, 39]
    assert depth[24, 40] == world.FAR
    np.testing.assert_allclose(rgb[0, 0], world.SKY, atol=1e-6)


def test_crowded_tile_keeps_the_second_chunk_and_masks_padding():
    # 64 almost transparent splats in front of a bright, opaque return.
    cloud = _cloud([1] * 64 + [4], [0.001] * 64 + [0.99], [[0, 0, 0]] * 64 + [[1, 0, 0]])
    rgb, depth = CAMERA(cloud, ORIGIN, IDENTITY)
    t = 0.999**64
    # The GPU may use TF32 for the block's weighted sum, rounding each weight.
    rtol = 2**-10 if jax.default_backend() == "gpu" else 1e-5
    np.testing.assert_allclose(rgb[23, 39, 0], t * (0.99 + 0.01 * world.SKY[0]), rtol=rtol)
    np.testing.assert_allclose(depth[23, 39], (1 - t + 4 * 0.99 * t) / (1 - 0.01 * t), rtol=rtol)


def test_far_rgb_scans_the_room_while_optical_depth_saturates():
    cloud = _cloud([20], [0.9], [[1, 0, 0]])._replace(rgb_range=100.0)
    rgb, depth = CAMERA(cloud, ORIGIN, IDENTITY)
    assert rgb[23, 39, 0] > 0.9
    assert depth[23, 39] == world.FAR


def test_proxy_from_rotated_gaussian_and_ply_formats(tmp_path):
    columns = (
        "x y z opacity f_dc_0 f_dc_1 f_dc_2 scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    )
    columns += [f"f_rest_{i}" for i in range(9)]
    # +90 degrees about x swaps y/z extents. The red SH lobe faces -X.
    row = [2, 0, 0, np.log(3), 0, 0, 0, *np.log([0.1, 0.2, 0.4]), 1, 1, 0, 0, 0, 0, 1, *([0] * 6)]
    values = np.array([row, [3, *row[1:]], [4, *row[1:]]], dtype="f")
    path = tmp_path / "small.ply"
    for fmt in ("ascii", "binary_little_endian"):
        with path.open("wb") as f:
            f.write(f"ply\nformat {fmt} 1.0\nelement vertex 3\n".encode())
            f.writelines(f"property float {k}\n".encode() for k in columns)
            f.write(b"end_header\n")
            if fmt == "ascii":
                np.savetxt(f, values)
            else:
                values.astype("<f4").tofile(f)
        cloud = splat.load_ply(path, bounds=[[1, -1, -1], [2.5, 1, 1]])
        boxes = splat.proxy_boxes(cloud, sigma=2)
        np.testing.assert_allclose(boxes, [[2, 0, 0, 0.2, 0.8, 0.4, 0.5, 0.5, 0.5]], atol=1e-6)
        assert splat.proxy_boxes(cloud, min_alpha=0.8).shape == (0, 9)
        assert world.clearance(boxes, jnp.array([2, 0, 0.49])) < 0
        assert world.clearance(boxes, jnp.array([2, 0, 0.51])) > 0
        rgb, depth = CAMERA(cloud, ORIGIN, IDENTITY)
        assert rgb[23, 39, 0] < 0.3
        np.testing.assert_allclose(depth[23, 39], 2.0, atol=1e-6)
        assert len(splat.load_ply(path, max_points=2).means) == 2
        with pytest.raises(ValueError, match="No Gaussians"):
            splat.load_ply(path, bounds=[[-1, -1, -1], [1, 1, 1]])


def test_batched_surface_render_and_empty_view():
    data = [
        splat.from_boxes(world.scene(s, 7)[0], seed=3, count=1024) for s in ("forest", "garage")
    ]
    clouds = jax.tree.map(lambda *x: np.stack(x), *data)
    pos = jnp.array([[0.0, 0.0, 1.6], [50.0, 0.0, 1.6]])
    rgb, depth = jax.jit(jax.vmap(splat.render, in_axes=(0, 0, None)))(clouds, pos, IDENTITY)
    assert rgb.shape == (2, 48, 80, 3) and depth.shape == (2, 48, 80)
    assert np.isfinite(rgb).all() and np.isfinite(depth).all()
    assert depth[0, 24, 40] < world.FAR
    np.testing.assert_array_equal(depth[1], world.FAR)
    assert len(splat.proxy_boxes(data[0], min_alpha=0)) == (data[0].alpha > 0).sum()


def test_training_sampler_covers_all_faces_and_skips_zero_size_boxes():
    box = jnp.array([[3, 2, 1, 2, 1, 0.4, 0.4, 0.6, 0.5]])
    boxes = jnp.concatenate((box, jnp.zeros_like(box)), axis=0)
    keys = jax.random.split(jax.random.key(0), 2)
    sample = jax.jit(jax.vmap(lambda key: splat.sample_boxes(boxes, key, count=256)))
    cloud = sample(keys)
    np.testing.assert_array_equal(cloud.means[0], cloud.means[1])
    assert not np.allclose(cloud.rgb[0], cloud.rgb[1])
    xyz = cloud.means[0][cloud.alpha[0] > 0]
    np.testing.assert_allclose(xyz.min(0), box[0, :3] - box[0, 3:6])
    np.testing.assert_allclose(xyz.max(0), box[0, :3] + box[0, 3:6])
    np.testing.assert_allclose((abs(xyz - box[0, :3]) - box[0, 3:6]).max(1), 0, atol=1e-6)


def test_pose_gradient_matches_local_finite_difference():
    cloud = _cloud([2], [0.85], [[1, 0, 0]])

    def intensity(y):
        rgb, _ = splat.render(cloud, jnp.array([0.0, y, 0.0]), IDENTITY, pose_grad=True)
        return rgb[23, 41, 1]

    intensity = jax.jit(intensity)
    grad = jax.grad(intensity)(0.0)
    estimate = (intensity(1e-3) - intensity(-1e-3)) / 2e-3
    assert abs(grad) > 0.1
    np.testing.assert_allclose(grad, estimate, rtol=0.001)


def test_pair_collection_tracks_relative_pose_and_current_depth(tmp_path):
    import json

    from scipy.spatial.transform import Rotation

    from rgb_yopo import collect, data

    columns = (
        "x y z opacity f_dc_0 f_dc_1 f_dc_2 scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    )
    path = tmp_path / "wall.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 1\n"
        + "".join(f"property float {col}\n" for col in columns)
        + "end_header\n5 0 1.5 5 0 1 0 -3 0 0 1 0 0 0\n"
    )
    out = tmp_path / "pairs.npz"
    args = [
        "--ply",
        str(path),
        "--pairs",
        "4",
        "--batch",
        "2",
        "--region",
        "0",
        "-0.5",
        "1",
        "1",
        "0.5",
        "2",
        "--out",
        str(out),
    ]
    collect.main(args)
    with pytest.raises(FileExistsError):
        collect.main(args)
    with np.load(out, allow_pickle=False) as pairs:
        assert json.loads(str(pairs["config"]))["pairs"] == 4
        assert pairs["images"].shape == (4, 2, 48, 80, 3) and pairs["images"].dtype == np.uint8
        assert pairs["depth"].shape == (4, 48, 80) and pairs["depth"].dtype == np.float32
        assert pairs["pose"].shape == (4, 7) and pairs["pose"].dtype == np.float32
        p, r = pairs["positions"], pairs["rotations"]
        rel = pairs["pose"]
        np.testing.assert_allclose(
            r[:, 1] @ Rotation.from_quat(rel[:, :4]).as_matrix(), r[:, 0], atol=1e-6
        )
        np.testing.assert_allclose(
            p[:, 1] + np.einsum("nij,nj->ni", r[:, 1], rel[:, 4:]), p[:, 0], atol=1e-6
        )
        rgb, depth = CAMERA(splat.load_ply(path), p[0, 1], r[0, 1])
        np.testing.assert_allclose(pairs["depth"][0], depth, atol=1e-5)
        np.testing.assert_allclose(pairs["images"][0, 1], rgb * 255, atol=0.51)
    assert set(data.load_pairs(out)) == {"images", "depth", "pose"}


def test_pair_rejection_keeps_entire_baseline_and_both_views_safe():
    from rgb_yopo import collect

    boxes = jnp.array([[0.0, 0.0, 1.0, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0]])
    region = jnp.array([[-2.0, -2.0, 0.0], [2.0, 2.0, 2.0]])
    positions = jnp.array(
        [
            [[-0.5, 0, 1], [0.5, 0, 1]],
            [[0.3, 0, 1], [0.3, 0, 1]],
            [[0.6, 0, 1], [0.8, 0, 1]],
            [[1.8, 0, 1], [2.1, 0, 1]],
        ]
    )
    np.testing.assert_array_equal(
        collect.safe(boxes, positions, region, 0.2), [False, False, True, False]
    )
