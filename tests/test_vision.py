import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.spatial.transform import Rotation

from zuanfeng.vision import FEATURE_DIM, FOCAL, HEIGHT, WIDTH, features, render


def test_rgb_pixels_only() -> None:
    # No simulation state: one cyan blob moved by hand in an otherwise black frame.
    black = jnp.zeros((1, HEIGHT, WIDTH, 3))
    cyan = black.at[:, 5:9, 6:10].set(jnp.array([0.15, 0.9, 1.0]))
    obs = features(jnp.concatenate([black, cyan, cyan[:, ::-1, ::-1], cyan[..., ::-1]]))
    assert obs.shape == (4, FEATURE_DIM)
    np.testing.assert_array_equal(obs[0], 0)
    assert np.all(np.asarray(obs[1, :2]) > 0)
    np.testing.assert_allclose(obs[1, :2], -obs[2, :2], atol=1e-5)
    np.testing.assert_array_equal(obs[3], 0)  # reversed RGB
    with pytest.raises(ValueError, match="RGB"):
        features(black[..., :1])


def test_noisy_rgb_batch() -> None:
    pos = jnp.array([[-1.5, -0.04, 0.02], [-0.75, 0.0, 0.0], [0.5, 0.0, 0.0]])
    rotation = Rotation.from_euler("x", jnp.array([[0.1], [0.0], [0.0]])).as_matrix()
    roll = jnp.array([0.5, -0.5, 0.0])
    half = jnp.tile(jnp.array([0.20, 0.055]), (3, 1))
    run = jax.jit(render)
    rgb = run(pos, rotation, roll, half, jax.random.key(4))
    assert rgb.shape == (3, HEIGHT, WIDTH, 3)
    assert 0 <= rgb.min() < rgb.max() <= 1
    np.testing.assert_array_equal(rgb, run(pos, rotation, roll, half, jax.random.key(4)))
    assert not jnp.array_equal(rgb, run(pos, rotation, roll, half, jax.random.key(5)))
    obs = features(rgb)
    angle = 0.5 * jnp.arctan2(obs[:2, 6], obs[:2, 5])
    np.testing.assert_allclose(angle, [0.4, -0.5], atol=0.03)
    assert obs[0, 0] > 0 > obs[0, 1]
    assert obs[0, 4] < obs[1, 4]
    np.testing.assert_array_equal(obs[2], 0)


def test_camera_gradient_and_singular_views() -> None:
    pos = jnp.array([[-1.0, 0.05, 0.10], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    rot = Rotation.from_euler("z", jnp.array([[0.0], [0.0], [jnp.pi / 2]])).as_matrix()

    def center(p: jax.Array, r: jax.Array) -> jax.Array:
        rgb = render(p, r, jnp.zeros(3), jnp.tile(jnp.array([0.20, 0.055]), (3, 1)))
        return features(rgb)[:, 0].sum()

    dp, dr = jax.jit(jax.grad(center, (0, 1)))(pos, rot)
    assert jnp.isfinite(dp).all() and jnp.isfinite(dr).all()
    assert dp[0, 1] < -1  # Leftward translation moves the gap right in the image.


@pytest.mark.render
def test_mujoco_fpv_geometry() -> None:
    """Check a tilted, off-axis gap against independent MuJoCo RGB pixels."""
    import mujoco

    from zuanfeng.camera_check import camera_frame, camera_model

    model = camera_model(np.array([0.20, 0.055]), scale=4)
    data = mujoco.MjData(model)
    pose = np.array([-0.95, 0.05, -0.08, 0, 0, 0, 1])
    with mujoco.Renderer(model, 144, 192) as renderer:
        rgb = camera_frame(renderer, data, pose, np.deg2rad(25))
        actual = features(jnp.asarray(rgb[None]) / 255)
    analytic = render(
        jnp.array([[-0.95, 0.05, -0.08]]),
        jnp.eye(3)[None],
        jnp.deg2rad(jnp.array([25.0])),
        jnp.array([[0.20, 0.055]]),
    )
    # Solid bars (MuJoCo) have visible sides, moving the centroid slightly.
    error_px = jnp.linalg.norm(features(analytic)[:, :2] - actual[:, :2]) * FOCAL / 3
    assert error_px < 0.125
    np.testing.assert_allclose(features(analytic), actual, atol=0.06)
