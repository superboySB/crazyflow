"""Regression checks against JAX with only camera frames and roll/pitch for inference."""

import shutil
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import deploy, vision
from zuanfeng import physics as ph
from zuanfeng import policy as net
from zuanfeng.evaluate import replay

BASE = Path("assets/policies/rgb.npz")
RESIDUAL = Path("assets/rgb2/controlled.npz")
GRU = Path("assets/rgb2/dagger.npz")
WINNER = Path("assets/rgb2/robustgru.npz")
BLACK = np.zeros((36, 48, 3), np.uint8)


def test_module_alone_without_simulator_or_vio(tmp_path: Path) -> None:
    shutil.copy(deploy.__file__, tmp_path / "deploy.py")
    shutil.copy(WINNER, tmp_path / "rgb.npz")
    script = """
import inspect
import sys
sys.path.insert(0, ".")
import numpy as np
from deploy import RGBPolicy
p = RGBPolicy("rgb.npz")
assert list(inspect.signature(p.predict).parameters) == ["rgb", "roll", "pitch"]
u = p.predict(np.zeros((36,48,3), np.uint8), 0., 0.)
assert u.shape == (4,) and u.dtype == np.float32 and np.isfinite(u).all()
assert not {"jax", "mujoco", "crazyflow", "zuanfeng", "optax"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)


def test_single_uint8_frame_and_jax_command() -> None:
    rgb = BLACK.copy()
    rgb[3:22, 8:11, :] = [38, 230, 255]
    rgb[3:6, 8:31, :] = [20, 184, 244]
    rgb[0, 3] = [0, 255, 255]
    image = jnp.asarray(rgb, jnp.float32)[None] / 255
    np.testing.assert_array_equal(deploy.features(BLACK), np.zeros(8))
    np.testing.assert_allclose(deploy.features(rgb), vision.features(image)[0], atol=2e-6)
    np.testing.assert_array_equal(
        deploy.features(rgb), deploy.features(rgb.astype(np.float32) / 255)
    )
    _, params = net.load_policy(BASE)
    action, _ = net.visual_step(
        params, image, jnp.array([[0.23, -0.19]]), ph.NEUTRAL[None], net.empty_history(params, 1)
    )
    p = deploy.RGBPolicy(BASE)
    np.testing.assert_allclose(p.predict(rgb, 0.23, -0.19), action[0], atol=2e-6)


@pytest.mark.parametrize("path", [BASE, RESIDUAL, GRU, WINNER])
def test_actual_jax_rollout_replayed_one_frame_at_a_time(path: Path) -> None:
    trace = replay(net.load_policy(path), seed=917, height=0.08, domain=1.5)
    frames = trace["rgb"]
    rp = np.asarray(ph.angles(trace["state"][:-1]))
    policy = deploy.RGBPolicy(path)
    # Previous actions also come from NumPy. Only the images and angles are replayed.
    commands = np.stack(
        [policy.predict(rgb, *angles) for rgb, angles in zip(frames, rp, strict=True)]
    )
    np.testing.assert_allclose(commands, trace["action"], rtol=0, atol=1e-5)
    assert commands.dtype == np.float32
    assert np.all(np.abs(commands) <= net.LIMIT) and np.all(commands[:, 3] >= 0)
    policy.reset()
    first = policy.predict(frames[0], *rp[0])
    np.testing.assert_array_equal(first, commands[0])
    first.fill(np.nan)
    np.testing.assert_array_equal(policy.predict(frames[1], *rp[1]), commands[1])


@pytest.mark.render
def test_numpy_drives_closed_loop_with_native_mujoco_uint8_images() -> None:
    import jax
    import mujoco

    from zuanfeng import camera_check, task

    scene = task.sample(jax.random.key(917), 1, height=0.08, domain=1.5)
    model = camera_check.camera_model(np.asarray(scene.half[0]), 1)
    data = mujoco.MjData(model)
    policy = deploy.RGBPolicy(WINNER)
    _, params = net.load_policy(WINNER)
    memory = net.empty_history(params, 1)
    x, prev, jax_prev = scene.initial, ph.NEUTRAL[None], ph.NEUTRAL[None]
    reference, step = jax.jit(net.visual_step), jax.jit(ph.step)
    with mujoco.Renderer(model, vision.HEIGHT, vision.WIDTH) as renderer:
        for disturbance in scene.disturbances:
            frame = camera_check.camera_frame(
                renderer, data, np.asarray(x[0, :7]), float(scene.roll[0])
            )
            assert frame.dtype == np.uint8
            angles = ph.angles(x)
            action = policy.predict(frame, *np.asarray(angles[0]))[None]
            image = jnp.asarray(frame, jnp.float32)[None] / 255
            jax_prev, memory = reference(params, image, angles, jax_prev, memory)
            np.testing.assert_allclose(action, jax_prev, rtol=0, atol=2e-5)
            x, _ = step(x, prev, action, disturbance)
            prev = action


def test_invalid_input_preserves_history_and_state_checkpoint_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kind='rgb'"):
        deploy.RGBPolicy("assets/policies/refine.npz")
    path = tmp_path / "invalid.npz"
    np.savez(path, kind="rgb", w0=np.zeros((13, 4)), b0=np.zeros(4))
    with pytest.raises(ValueError, match="frame stack"):
        deploy.RGBPolicy(path)
    policy = deploy.RGBPolicy(BASE)
    for bad in (BLACK[..., 0], BLACK[..., :1], BLACK.astype(np.int32), BLACK + 1.1, BLACK * np.nan):
        with pytest.raises(ValueError, match="RGB"):
            policy.predict(bad, 0, 0)
    with pytest.raises(ValueError, match="roll and pitch"):
        policy.predict(BLACK, 0.0, np.nan)
    np.testing.assert_array_equal(
        policy.predict(BLACK, 0, 0), deploy.RGBPolicy(BASE).predict(BLACK, 0, 0)
    )
