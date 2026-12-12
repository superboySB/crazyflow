"""Compare standalone single-frame RGB inference against the recurrent JAX policy."""

import shutil
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import deploy, vision
from zuanfeng import physics as ph
from zuanfeng import policy as net

CHECKPOINT = Path("assets/policy.npz")
BLACK = np.zeros((480, 640, 3), np.uint8)


def _parameters() -> dict[str, jax.Array]:
    return net.load_policy(CHECKPOINT)


def _assert_commands(
    policy: deploy.RGBPolicy, actual: np.ndarray, expected: np.ndarray | jax.Array, atol: float
) -> None:
    # Use a common 6 rad/s reference for rate channels, including the ±10 rad/s variants.
    scale = np.ones(4, np.float32)
    if policy.rate:
        scale[:2] = net.RATE_SCALE[:2]
    np.testing.assert_allclose(actual / scale, np.asarray(expected) / scale, rtol=0, atol=atol)


def _image() -> np.ndarray:
    rgb = BLACK.copy()
    rgb[180:236, 205:427] = [38, 230, 255]
    rgb[184:232, 209:423] = 0
    rgb[184:231, 423:427] = [60, 158, 198]
    rgb[0, 210:280] = [0, 255, 255]
    return rgb


def test_module_alone_without_simulator_or_vio(tmp_path: Path) -> None:
    shutil.copy(deploy.__file__, tmp_path / "deploy.py")
    shutil.copy(CHECKPOINT, tmp_path / "rgb.npz")
    script = """
import inspect
import sys
sys.path.insert(0, ".")
import numpy as np
from deploy import RGBPolicy
p = RGBPolicy("rgb.npz")
assert list(inspect.signature(p.predict).parameters) == ["rgb", "roll", "pitch"]
u = p.predict(np.zeros((480,640,3), np.uint8), 0., 0.)
assert u.shape == (4,) and u.dtype == np.float32 and np.isfinite(u).all()
assert not {"jax", "mujoco", "crazyflow", "zuanfeng", "optax"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, check=True)


def test_native_camera_features_and_black_frames() -> None:
    assert (vision.WIDTH, vision.HEIGHT, vision.HFOV_DEG) == (640, 480, 120)
    np.testing.assert_array_equal(deploy.features(BLACK), np.zeros(8))
    faint = BLACK.copy()
    faint[235, 309] = [20, 128, 135]
    for frame in (_image(), faint, _image()[::-1, ::-1]):
        expected = vision.features(jnp.asarray(frame, jnp.float32)[None] / 255)
        actual = deploy.features(frame)
        assert actual.shape == (8,) and actual.dtype == np.float32
        np.testing.assert_allclose(actual, expected[0], atol=3e-6, rtol=0)


def test_recurrent_actions_match_jax_with_and_without_visible_leds() -> None:
    params = _parameters()
    reference = jax.jit(net.visual_step)
    prev, memory = ph.NEUTRAL[None], net.empty_history(params, 1)
    policy = deploy.RGBPolicy(CHECKPOINT)
    # Both policies track their own actions and memory, including on black frames.
    for i, frame in enumerate((_image(), np.roll(_image(), 22, 1), BLACK, BLACK, _image())):
        rp = jnp.array([[0.13 - i * 0.03, 0.07 + i * 0.01]])
        image = deploy.encode(frame, np.asarray(rp[0]))[None]
        prev, memory = reference(params, image, rp, prev, memory)
        action = policy.predict(frame, *np.asarray(rp[0]))
        _assert_commands(policy, action, prev[0], atol=1e-5)


def test_reset_and_rejected_frames_do_not_leak_history() -> None:
    a, b = deploy.RGBPolicy(CHECKPOINT), deploy.RGBPolicy(CHECKPOINT)
    frame = _image()
    first = a.predict(frame, 0.15, -0.13)
    first.fill(np.nan)  # Mutating a returned action must not affect the next frame.
    reference = b.predict(frame, 0.15, -0.13)
    for bad in (
        BLACK[None],
        BLACK[..., 0],
        BLACK[..., :1],
        BLACK[::8, ::8],
        BLACK.transpose(1, 0, 2),
        BLACK.astype(np.float32),
        BLACK.astype(np.uint16),
    ):
        with pytest.raises(ValueError, match="uint8 RGB"):
            a.predict(bad, 0, 0)
    for bad_angle in (np.nan, np.inf, [0], "0", 1j, True):
        with pytest.raises(ValueError, match="roll and pitch"):
            a.predict(BLACK, 0, bad_angle)
    np.testing.assert_array_equal(a.predict(BLACK, 0, 0), b.predict(BLACK, 0, 0))
    a.reset()
    np.testing.assert_array_equal(a.predict(frame, 0.15, -0.13), reference)


def test_rejects_non_rgb_and_non_recurrent_weights(tmp_path: Path) -> None:
    path = tmp_path / "invalid.npz"
    params = _parameters()
    np.savez(path, kind="state", **params)
    with pytest.raises(ValueError, match="kind='rgb'"):
        deploy.RGBPolicy(path)
    np.savez(path, kind="rgb", w0=np.zeros((14, 4)), b0=np.zeros(4))
    with pytest.raises(ValueError, match="GRU"):
        deploy.RGBPolicy(path)


@pytest.mark.parametrize(
    ("kind", "head"),
    [
        ("rgb", "out"),
        ("rgb_rate", "rate"),
        ("rgb_wide", "wide"),
        ("rgb_acro", "acro"),
        ("rgb_rate10", "rate10"),
    ],
)
def test_rejects_invalid_gru_weights(tmp_path: Path, kind: str, head: str) -> None:
    path = tmp_path / "invalid.npz"
    rate = net.init_rate(jax.random.key(57))
    params = {k.replace("rate_", head + "_"): v for k, v in rate.items()}
    np.savez(path, kind=kind, **{**params, "embed_w": np.zeros((17, 128))})
    with pytest.raises(ValueError, match="embed"):
        deploy.RGBPolicy(path)
    np.savez(path, kind=kind, **{**params, head + "_b": np.full(4, np.nan)})
    with pytest.raises(ValueError, match="Nonfinite"):
        deploy.RGBPolicy(path)


@pytest.mark.render
def test_replay_native_mujoco_rollout_without_state_input() -> None:
    from zuanfeng.evaluate import replay

    trace = replay(_parameters(), seed=917)
    frames = trace["rgb"]
    assert frames.dtype == np.uint8 and frames.shape == (ph.STEPS, 480, 640, 3)
    assert np.any(frames[0])
    angles = trace["roll_pitch"]
    assert angles.shape == (ph.STEPS, 2)
    np.testing.assert_allclose(angles, ph.angles(trace["state"][:-1]), atol=1e-6, rtol=0)
    policy = deploy.RGBPolicy(CHECKPOINT)
    assert policy.control == trace["control"]
    commands = np.stack([policy.predict(rgb, *rp) for rgb, rp in zip(frames, angles, strict=True)])
    _assert_commands(policy, commands, trace["action"], atol=2e-5)


@pytest.mark.render
@pytest.mark.parametrize("checkpoint", [CHECKPOINT, Path("assets/comparison.npz")])
def test_steep_rgb_replay_matches_standalone_policy(checkpoint: Path) -> None:
    from zuanfeng.evaluate import replay

    p = net.load_policy(checkpoint)
    assert "thresholds" in p
    flight = replay(p, seed=417, roll=np.deg2rad(-64))
    actor = deploy.RGBPolicy(checkpoint)
    frames, angles = flight["rgb"], flight["roll_pitch"]
    commands = np.stack([actor.predict(rgb, *rp) for rgb, rp in zip(frames, angles, strict=True)])
    assert actor.expert_index == len(p["thresholds"])
    # Independent float32 GRU recurrences feed their own outputs back for all
    # 32 frames. Compare in the actual network units of the steepest head.
    scale = np.asarray(net.FAST_SCALE if actor.rate else net.ACRO_SCALE)
    np.testing.assert_allclose(commands / scale, flight["action"] / scale, atol=1e-4, rtol=0)


@pytest.mark.render
def test_standalone_closed_loop_resets_between_batches() -> None:
    from zuanfeng import camera, task

    agents = [deploy.RGBPolicy(CHECKPOINT) for _ in range(2)]
    scene = task.sample(jax.random.key(1933), len(agents))
    first = camera.fly(agents, scene, record=True)
    second = camera.fly(agents, scene, record=True)
    np.testing.assert_array_equal(first["action"], second["action"])
    np.testing.assert_array_equal(first["ticks"], second["ticks"])
    for stream in range(len(agents)):
        check = deploy.RGBPolicy(CHECKPOINT)
        for image, rp, cmd in zip(
            first["rgb"][:, stream],
            first["roll_pitch"][:, stream],
            first["action"][:, stream],
            strict=True,
        ):
            np.testing.assert_array_equal(check.predict(image, *rp), cmd)
