"""Validate the archived SITL evidence without downloading PX4 or running a daemon."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from firmware.prepare import HEADER_SHA, TAR_SHA, selftest
from raptor.official.weights import TENSOR_SHA256, tensor_digest

RELEASE = Path(__file__).resolve().parents[1] / "release"


@pytest.mark.parametrize(
    "variant,model",
    [
        ("official", "official/raptor.npz"),
        ("trained", "selected.npz"),
        ("hf", "stability/actor.npz"),
        ("lag", "lag.npz"),
    ],
)
def test_sitl(variant: str, model: str) -> None:
    """Check the firmware, compiled model, uORB history, controls and flight statistics."""
    directory = RELEASE / "sitl" / variant
    path = RELEASE / model
    with np.load(path) as data:
        weights = dict(data)
    digest = tensor_digest(weights)
    report = json.loads((directory / "test.json").read_text())
    build = report["build"]
    assert build["px4"] == "935addf1d6bec6e955b155494a52e7eb4b750eb3"
    assert build["policy_tar_sha256"] == TAR_SHA
    if variant == "official":
        assert digest == TENSOR_SHA256
        assert build["compiled_header_sha256"] == HEADER_SHA
        assert build["npz_sha256"] is None
        assert report["direct"]["raw_upstream_max_abs"] < 1e-4
    else:
        assert digest != TENSOR_SHA256
        assert build["npz_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert report["direct"]["raw_upstream_max_abs"] is None
    settings = [("test", 100, 1.0)]
    if variant != "lag":
        settings.extend([("test400", 400, 1.0), ("test500", 500, 1.0)])
    if variant != "hf":
        settings.append(("fast", 100, 1.0))
    if variant in ("official", "trained"):
        settings.extend([("motor-0.5", 100, 0.5), ("motor-1.6", 100, 1.6)])
    for name, hz, response in settings:
        record = json.loads((directory / f"{name}.json").read_text())
        assert record["tensor_sha256"] == digest
        assert record["build"] == build
        assert record["binary_sha256"] == report["binary_sha256"]
        assert record["direct"]["steps"] == 1000
        assert record["direct"]["raw_jax_max_abs"] < 1e-4
        assert record["direct"]["motor_remap_max_abs"] < 1e-6
        assert record["native_probe"]["history_independence_max_abs"] == 0
        assert record["native_probe"]["clipped_jax_max_abs"] < 1e-4
        log = "\n".join(record["firmware_log"])
        assert "PX4 version: Release 1.18.0" in log
        assert "Checkpoint test passed" in log
        assert f"Setting force_sync_native = {hz} Hz / 100 Hz = {hz // 100}" in log
        run = record["flight"]
        assert f"mc_raptor: cycle: {run['steps'] + 130} events" in log
        assert run["backend"] == "mc_raptor"
        assert run["control_hz"] == hz and run["physics_hz"] == 2000
        assert run["warmup_seconds"] == 6
        assert run["radius_m"] == (1.28 if name == "fast" else 1)
        assert run["period_s"] == (4 if name == "fast" else 6)
        assert run["response_scale"] == response and run["mass_scale"] == 1.0
        assert run["action_jax_max_abs"] < 1e-4
        if run["complete"]:
            assert run["steps"] == 18 * hz
            assert run["first_failure_s"] == run["first_missing_sample_s"] == 18
            assert not run["failure_reason"] and not run["missing_scored_samples"]
            np.testing.assert_allclose(np.mean(run["tv_per_s"]), run["mean_tv_per_s"])
            np.testing.assert_allclose(run["penalty_cm"], 100 * run["rms_3d_100hz_m"], rtol=1e-6)
        else:
            # No survivor-only metric is reported for a truncated flight.
            assert run["rms_3d_m"] is None and run["mean_tv_per_s"] is None
            assert run["failure_reason"] and run["first_failure_s"] < 18
            tick = round(run["first_failure_s"] * 2000)
            assert run["steps"] == tick // (2000 // hz) + 1
            valid = (tick + 19) // 20
            assert run["first_missing_sample_s"] == valid / 100
            missing = 1800 - max(600, valid)
            assert run["missing_scored_samples"] == missing
            assert 100 * np.sqrt(missing / 1200) <= run["penalty_cm"] <= 100
    if variant in ("hf", "lag"):
        return
    trace = directory / "trace.npz"
    assert hashlib.sha256(trace.read_bytes()).hexdigest() == report["trace_sha256"]
    with np.load(trace) as data:
        assert all(np.isfinite(data[key]).all() for key in data)
        assert np.all(np.diff(data["uorb_sample_us"]) > 0)
        np.testing.assert_allclose(data["time"], np.arange(1800) / 100, atol=2e-6)
        action = data["action"]
        motors = data["actuator_motors"]
        assert np.all((motors >= 0) & (motors <= 1))
        np.testing.assert_array_equal(2 * motors[:, [0, 3, 1, 2]] - 1, action)
        delta = np.abs(np.diff(motors[599:], axis=0))
        np.testing.assert_allclose(
            delta.sum(axis=0, dtype=float) / 12, report["flight"]["tv_per_s"]
        )
        np.testing.assert_allclose(delta.max(), report["flight"]["peak_motor_change"])
        history = data["raptor_previous"]
        np.testing.assert_array_equal(history[0], np.zeros(4))
        np.testing.assert_allclose(history[1:], action[:-1], atol=2e-7)
        # Independent replay at 100 Hz. Reconstruct the features with SciPy
        # and the GRU with NumPy from the recorded physical states.
        obs = np.column_stack(
            (
                np.clip(data["pos"] - data["target"], -0.5, 0.5),
                Rotation.from_quat(data["quat"]).as_matrix().reshape(-1, 9),
                np.clip(data["vel"] - data["target_velocity"], -1, 1),
                data["omega"],
                history,
            )
        ).astype(np.float32)
        np.testing.assert_allclose(data["obs"], obs, atol=1e-6)
        replay = np.clip(selftest(weights, obs), -1, 1)
        np.testing.assert_allclose(action, replay, atol=1e-4)
        np.testing.assert_allclose(action, data["jax_action"], atol=1e-4)
        error = data["pos"][600:] - data["target"][600:]
        axis_rms = np.sqrt(np.mean(error**2, axis=0))
        np.testing.assert_allclose(axis_rms, report["flight"]["rms_xyz_m"], atol=1e-7)
        np.testing.assert_allclose(
            np.linalg.norm(axis_rms), report["flight"]["rms_3d_m"], atol=1e-7
        )
