"""Test offline command replay with synthetic camera samples."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from zuanfeng.deploy import RGBPolicy
from zuanfeng.predict import predict


def test_prediction_only_uses_frames_angles_and_resets(tmp_path: Path) -> None:
    recording = tmp_path / "rgb.npz"
    output = tmp_path / "commands.npz"
    rgb = np.zeros((4, 480, 640, 3), np.uint8)
    rp = np.array([[0.1, 0.0], [0.2, -0.1]] * 2, np.float32)
    decision = np.array([0, 1, 0, 1])
    np.savez(recording, rgb=rgb, roll_pitch=rp, decision=decision)
    script = """
import sys
from zuanfeng.predict import main
main()
assert not {'jax', 'mujoco', 'crazyflow', 'optax'} & sys.modules.keys()
"""
    cmd = [sys.executable, "-c", script, "--input", str(recording)]
    data = subprocess.check_output([*cmd, "--output", str(output)])
    assert json.loads(data)["episodes"] == 2
    with np.load(output) as saved:
        assert str(saved["control"]) == "rate-multi"
        np.testing.assert_array_equal(saved["decision"], decision)
        action = saved["action"]
        np.testing.assert_array_equal(action[:2], action[2:])
        assert not np.array_equal(action[0], action[1])

    # Deliberately incorrect reference commands cannot influence inference.
    np.savez(
        recording,
        rgb=rgb,
        roll_pitch=rp,
        decision=decision,
        action=action + 1,
        control="rate-multi",
    )
    summary = json.loads(subprocess.check_output([*cmd, "--check"]))
    np.testing.assert_allclose(summary["max_abs_error"], 1, atol=1e-6)
    other = [*cmd, "--checkpoint", "assets/comparison.npz"]
    assert json.loads(subprocess.check_output(other))["control"] == "attitude-multi"
    result = subprocess.run([*other, "--check"], capture_output=True)
    assert result.returncode == 2 and b"different control types" in result.stderr


def test_prediction_rejects_missing_frames_and_non_rgb() -> None:
    policy = RGBPolicy("assets/policy.npz")
    rgb = np.zeros((2, 480, 640, 3), np.uint8)
    rp = np.zeros((2, 2))
    with pytest.raises(ValueError, match="decision 0"):
        predict(policy, rgb, rp, np.array([0, 2]))
    with pytest.raises(ValueError, match="roll_pitch"):
        predict(policy, rgb, rp[:1], np.arange(2))
    with pytest.raises(ValueError, match="uint8 RGB"):
        predict(policy, rgb[..., 0], rp, np.arange(2))
