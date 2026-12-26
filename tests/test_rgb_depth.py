"""dani-yopo camera, frozen checkpoints and Crazyflie integration."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rgb_yopo import depth_yopo, routes, world


def test_depth_is_axial_and_8bit():
    # Even at the image margins the axial distance to an orthogonal wall is fixed.
    wall = jnp.array([[7.5, 0, 0, 0.5, 10, 10, 1, 1, 1]])
    frame = depth_yopo.depth_image(wall, jnp.zeros(3), jnp.eye(3))
    assert frame.shape == (96, 160, 1)
    np.testing.assert_allclose(frame, 89 / 255)
    reverse = jnp.diag(jnp.array([-1, -1, 1]))
    np.testing.assert_allclose(depth_yopo.depth_image(wall, jnp.zeros(3), reverse), 1)


def test_space_scale_maps_physical_depth_to_original_sensor_units():
    # A reflector at 7 m with q=1/2 should produce the same samples as one at 14 m.
    wall = jnp.array([[7.5, 0, 0, 0.5, 10, 10, 1, 1, 1]])
    short = depth_yopo.depth_image(wall, jnp.zeros(3), jnp.eye(3), space_scale=0.5)
    far = depth_yopo.depth_image(wall.at[:, :6].multiply(2), jnp.zeros(3), jnp.eye(3))
    np.testing.assert_array_equal(short, far)
    with pytest.raises(ValueError, match="space scale"):
        depth_yopo.make(space_scale=0)


def test_reject_corrupt_checkpoint(tmp_path, monkeypatch):
    weight = tmp_path / "bad.npz"
    weight.write_bytes(b"truncated")
    monkeypatch.setitem(depth_yopo._DIGEST, weight, "0" * 64)
    with pytest.raises(ValueError, match="Wrong dani-yopo checkpoint"):
        depth_yopo.load(weight)


@pytest.mark.parametrize(
    "weight,choice,cost,position",
    [
        (
            depth_yopo.DEFAULT,
            [7, 0, 7],
            [0.928561, 1.389062, 1.374623],
            [
                [5.569278, -0.401915, -1.068268],
                [6.259439, 4.090295, 0.714446],
                [5.702062, 0.899220, 1.542351],
            ],
        ),
        (
            depth_yopo.WEIGHT,
            [6, 5, 7],
            [1.634476, 1.972461, 1.250842],
            [
                [5.978621, 0.625429, -1.132018],
                [6.921857, 4.409141, -1.791937],
                [5.272962, 0.184060, 1.062743],
            ],
        ),
    ],
)
def test_native_depth_predictions_and_hover_departure(weight, choice, cost, position):
    if not weight.is_file():
        pytest.skip("Run ./fetch-yopo to check the independent depth policies")
    # Replay model.apply + planner.decode outputs from dani-yopo at 961dea9.
    depth = np.ones((3, 96, 160, 1), np.float32)
    depth[1, :, 55:130, 0] = 0.2
    depth[2, 40:, :, 0] = 0.15
    obs = np.array(
        [
            [0, 0, 0, 0, 0, 0, 9, 0, 0],
            [3, 1, 0, -0.2, 0, 0.2, 12, -1, 0],
            [2, -0.2, 0.2, 0.5, 0.3, -0.2, 7, 1, 0.5],
        ],
        np.float32,
    ).reshape(3, 3, 3)
    curves, scores = jax.jit(depth_yopo.predict)(depth_yopo.load(weight), depth, obs)
    np.testing.assert_array_equal(scores.argmin(-1), choice)
    np.testing.assert_allclose(scores.min(-1), cost, atol=1e-5)
    np.testing.assert_allclose(curves[np.arange(3), choice, 3], position, atol=3e-5)

    start = np.array([[0, 0, 1.6]], "f")
    goal = np.array([[10, 0, 1.6]], "f")
    boxes = np.zeros((1, 2, 9), "f")
    boxes[0, :, :6] = [[7, 0, -0.1, 16, 9, 0.1], [7, 0, 3.3, 16, 9, 0.1]]
    ticks = np.asarray(depth_yopo.make(3.0, weight)(start, goal, boxes, 9))
    assert ticks.shape == (1, 1350, 17)
    assert np.isfinite(ticks).all()
    near = np.linalg.norm(ticks[0, :, :3] - goal, axis=-1) < 0.9
    assert near.any()
    heights = ticks[0, : near.argmax() + 1, 2]
    assert np.all((heights > 0.1) & (heights < 3.1))


def test_half_scale_departs_and_avoids_screen():
    if not depth_yopo.DEFAULT.is_file():
        pytest.skip("Run ./fetch-yopo to check the half-scale depth policy")
    route = routes.route("screen", routes.SEEDS["dev"] + 1)
    assert route.blocked
    start, goal, boxes = routes.batch([route])
    run = depth_yopo.make(3.0, depth_yopo.DEFAULT, space_scale=0.5)
    path = run(start, goal, boxes, 6)[0, :, :3]
    near = np.linalg.norm(np.asarray(path) - route.goal, axis=-1) <= routes.TOLERANCE
    assert near.any()
    assert world.clearance(route.boxes, path[: near.argmax() + 1]).min() > 0
