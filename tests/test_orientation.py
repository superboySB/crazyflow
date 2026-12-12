"""Check first-frame routing from RGB moments and measured roll/pitch alone."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import physics as ph
from zuanfeng import task, vision
from zuanfeng.orientation import abs_roll_deg


def test_tilt_corrected_axis_preserves_batch_shape_and_matches_jax() -> None:
    # Forward-project a known covariance at an off-axis point under pitch and roll.
    target = np.array([[-70, -45, -25], [0, 40, 64]], np.float32)
    roll, pitch = np.deg2rad([22.0, -28.0])
    y, z = 0.21, -0.28
    cr, sr = np.cos(roll), np.sin(roll)
    sp, cp = np.sin(pitch), np.cos(pitch)
    camera_roll = np.array([[cr, sr], [-sr, cr]])
    projection = camera_roll @ np.array([[1.0, sp * y], [0.0, cp + sp * z]])
    theta = np.deg2rad(target)
    u = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    covariance = 0.1 * np.eye(2) + u[..., :, None] * u[..., None, :]
    image = projection @ covariance @ projection.T
    trace = np.trace(image, axis1=-2, axis2=-1)
    q = np.zeros((*target.shape, 8), np.float32)
    q[..., :2] = 3 * camera_roll @ [y, z]
    q[..., 5] = 0.91 * (image[..., 0, 0] - image[..., 1, 1]) / trace
    q[..., 6] = 0.91 * 2 * image[..., 0, 1] / trace
    q[..., 7] = 1
    rp = np.broadcast_to(np.array([roll, pitch], np.float32), (*target.shape, 2))
    expected = np.abs(target)
    np.testing.assert_allclose(abs_roll_deg(q, rp), expected, atol=2e-5)
    predict = jax.jit(lambda x, a: abs_roll_deg(x, a, xp=jnp))
    np.testing.assert_allclose(predict(q, rp), expected, atol=2e-5)
    assert np.ndim(abs_roll_deg(q[0, 0], rp[0, 0])) == 0


def test_black_low_confidence_and_isotropic_images_fall_back_to_zero() -> None:
    q = np.zeros((3, 8), np.float32)
    q[1, 5:] = [-0.5, 0.5, 0.2]
    q[2, 7] = 1.0
    rp = np.full((3, 2), 0.6, np.float32)
    np.testing.assert_array_equal(abs_roll_deg(q, rp), np.zeros(3))
    np.testing.assert_array_equal(abs_roll_deg(q, rp, xp=jnp), np.zeros(3))
    grad = jax.grad(lambda x: abs_roll_deg(x, rp, xp=jnp).sum())(q)
    assert np.isfinite(grad).all()


def test_first_training_frames_recover_unsigned_tilt() -> None:
    scene = task.sample(jax.random.key(9853), 128, max_roll=75)
    x = scene.initial
    image = vision.render(
        x[:, :3], ph.rotation(x), scene.roll, scene.half, scene.sensor_keys[0], augment=True
    )
    q = vision.features(image)
    predicted = abs_roll_deg(q, ph.angles(x), xp=jnp)
    np.testing.assert_allclose(predicted, np.abs(np.rad2deg(scene.roll)), atol=1.6)


@pytest.mark.render
def test_first_mujoco_frames_recover_unsigned_tilt() -> None:
    import mujoco

    from zuanfeng import camera, deploy

    scene = task.sample(jax.random.key(573), 4)
    model = camera.camera_model(np.asarray(scene.half[0]))
    data = mujoco.MjData(model)
    rp = np.asarray(ph.angles(scene.initial))
    with mujoco.Renderer(model, vision.HEIGHT, vision.WIDTH) as renderer:
        for i, target in enumerate([-70.0, -35.0, 30.0, 64.0]):
            pose = np.asarray(scene.initial[i, :7])
            frame = camera.camera_frame(renderer, data, pose, np.deg2rad(target))
            q = deploy.encode(frame, rp[i])
            np.testing.assert_allclose(abs_roll_deg(q, rp[i]), abs(target), atol=1.6)
