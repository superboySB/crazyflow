"""Repeat the SITL reference vectors, native uORB checks and Crazyflow flight."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from firmware import Sample, Sitl
from raptor.loop import external
from raptor.official import policy
from raptor.official.weights import TENSOR_SHA256, WEIGHTS, tensor_digest

Weights = dict[str, np.ndarray]


def sha(path: Path) -> str:
    """Record a digest of the exact file used in this run."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual: np.ndarray, expected: np.ndarray, atol: float = 1e-4) -> float:
    """Record a maximum error, failing on invalid values or threshold violations."""
    if not np.isfinite(actual).all():
        raise FloatingPointError("non-finite SITL result")
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)
    return float(np.max(np.abs(actual - expected)))


def actions(weights: Weights, obs: np.ndarray, ratio: int = 1) -> np.ndarray:
    """Re-evaluate the same observations. Commit GRU memory at 100 Hz."""
    initial = jnp.broadcast_to(weights["initial_hidden"], (*obs.shape[1:-1], 16))

    def tick(state: jax.Array, data: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        i, x = data
        candidate, raw = policy(weights, state, x)
        return jnp.where(i % ratio == 0, candidate, state), raw

    _, raw = jax.lax.scan(tick, initial, (jnp.arange(len(obs)), jnp.asarray(obs)))
    return np.asarray(raw)


def history(samples: list[Sample], ratio: int) -> np.ndarray:
    """Reconstruct the history entering the actor from individual uORB samples."""
    # raptor_input reports the last clipped action. RLtools feeds the GRU
    # its average since the previous native step, including the current tick.
    previous = np.stack([s.previous for s in samples])
    if ratio == 1:
        return previous
    result = previous.copy()
    for i in range(2, len(samples)):
        start = 1 + (i - 1) // ratio * ratio
        result[i] = np.mean(previous[start : i + 1], axis=0)
    return result


def direct(px4: Sitl, weights: Weights, official: bool) -> dict:
    """Use all official PX4 test inputs, even for a newly trained policy."""
    with np.load(WEIGHTS.with_name("vectors.npz")) as data:
        x, labels = data["px4_input"], data["px4_output"]
    if x.shape != (500, 2, 22):
        raise ValueError("Expected two 500-step sequences from the PX4 blob")
    actual, motors = np.empty_like(labels), np.empty_like(labels)
    for lane in range(x.shape[1]):
        px4.reset()
        for i, obs in enumerate(x[:, lane]):
            actual[i, lane] = px4.step(obs)
            motors[i, lane] = px4.last.motors
    expected = actions(weights, x)
    mapped = 0.5 * (np.clip(actual[..., [0, 2, 3, 1]], -1, 1) + 1)
    return {
        "backend": px4.backend,
        "steps": int(np.prod(x.shape[:2])),
        "raw_jax_max_abs": close(actual, expected),
        "raw_upstream_max_abs": close(actual, labels) if official else None,
        "motor_remap_max_abs": close(motors, mapped, 1e-7),
        "saturated_channels": int(np.count_nonzero(np.abs(actual) > 1)),
    }


def native_probe(px4: Sitl, weights: Weights) -> dict:
    """Trigger clipping, recurrent resets and large rotations without flying."""
    rng = np.random.default_rng(1810)
    x = rng.uniform(-2, 2, (64, 22)).astype(np.float32)
    x[:, 15:18] *= 5
    for rotation in x[:, 3:12]:
        q, _ = np.linalg.qr(rotation.reshape(3, 3))
        q[:, 0] *= np.sign(np.linalg.det(q))
        rotation[:] = q.ravel()
    actual = []
    for supplied in (-1, 1):
        px4.reset()
        x[:, 18:] = supplied
        samples = []
        for obs in x:
            px4.native(obs)
            samples.append(px4.last)
        actual.append(np.stack([s.action for s in samples]))
    # The real module owns previous_action. Use that same history for JAX.
    ratio = px4.hz // 100
    x[:, 18:] = history(samples, ratio)
    x[:, :3] = np.clip(x[:, :3], -0.5, 0.5)
    x[:, 12:15] = np.clip(x[:, 12:15], -1, 1)
    close(x[0, 18:], np.zeros(4), 0)
    close(np.stack([s.previous for s in samples[1:]]), actual[1][:-1], 2e-7)
    return {
        "steps_per_reset": len(x),
        "history_independence_max_abs": close(actual[0], actual[1], 0),
        "clipped_jax_max_abs": close(actual[1], np.clip(actions(weights, x, ratio), -1, 1)),
        "saturated_channels": int(np.count_nonzero(np.abs(actual[1]) == 1)),
    }


def flight(
    px4: Sitl,
    weights: Weights,
    mass: float,
    response: float,
    physics: int,
    period: float,
    radius: float,
) -> tuple[dict, dict]:
    """Fly using firmware motor readback. Run JAX on the recorded states afterwards."""
    px4.reset()
    samples = []

    references = []

    def control(*state: np.ndarray) -> np.ndarray:
        references.append(state[-1])
        action = px4.native_state(*state)
        samples.append(px4.last)
        return action

    trace = external(
        None,
        native_state=control,
        seconds=18,
        hz=px4.hz,
        physics=physics,
        mass=mass,
        response=response,
        period=period,
        radius=radius,
        stop_on_failure=True,
    )
    trace.update(
        target_velocity=np.stack(references)[:, 3:],
        uorb_sample_us=np.array([s.timestamp_sample for s in samples]),
        actuator_motors=np.stack([s.motors for s in samples]),
        raptor_previous=np.stack([s.previous for s in samples]),
    )
    failure_code = int(trace["failure_code"])
    tick = int(trace["stop_tick"])
    expected = tick // (physics // px4.hz) + int(bool(failure_code))
    if len(samples) != expected or np.any(np.diff(trace["uorb_sample_us"]) <= 0):
        raise RuntimeError("Missing fresh actuator_motors samples")
    obs = trace["obs"].copy()
    ratio = px4.hz // 100
    averaged = history(samples, ratio)
    history_error = close(obs[:, 18:], averaged, 5e-7)
    obs[:, 18:] = averaged
    trace["jax_action"] = np.clip(actions(weights, obs, ratio), -1, 1)
    valid = trace["valid"] & (trace["time"] >= 6)
    error = trace["pos"][valid] - trace["target"][valid]
    distance = np.linalg.norm(error, axis=-1)
    # Include the transition into t=6 s. Hold between updates adds zero TV.
    delta = np.abs(np.diff(trace["actuator_motors"][6 * px4.hz - 1 :], axis=0))
    variation = delta.sum(axis=0, dtype=float) / 12
    if not np.isfinite(distance).all():
        raise FloatingPointError("non-finite trajectory")
    valid_100 = distance[::ratio]
    omitted = 1200 - len(valid_100)
    penalty = np.sqrt((np.sum(valid_100.astype(float) ** 2) + omitted) / 1200.0)
    reasons = ["position", "altitude", "angular_rate", "tilt", "nonfinite"]
    complete = not failure_code
    return {
        "backend": "mc_raptor",
        "period_s": period,
        "radius_m": radius,
        "complete": int(complete),
        "first_failure_s": tick / physics,
        "first_missing_sample_s": int(trace["valid"][::ratio].sum()) / 100,
        "failure_reason": [name for i, name in enumerate(reasons) if failure_code & (1 << i)],
        "missing_scored_samples": omitted,
        "penalty_cm": float(penalty) * 100,
        "steps": len(samples),
        "control_hz": px4.hz,
        "physics_hz": physics,
        "warmup_seconds": 6,
        "mass_scale": mass,
        "response_scale": response,
        "action_jax_max_abs": close(trace["action"], trace["jax_action"]),
        "history_max_abs": history_error,
        "first_uorb_motors": samples[0].motors.tolist(),
        "rms_xyz_m": np.sqrt(np.mean(error**2, axis=0)).tolist() if complete else None,
        "rms_3d_m": float(np.sqrt(np.mean(distance**2))) if complete else None,
        "rms_3d_100hz_m": float(np.sqrt(np.mean(distance[::ratio] ** 2))) if complete else None,
        "peak_3d_m": float(distance.max()) if complete else None,
        "tv_per_s": variation.tolist() if complete else None,
        "mean_tv_per_s": float(variation.mean()) if complete else None,
        "peak_motor_change": float(delta.max()) if complete else None,
    }, trace


def verify(
    binary: Path,
    model: Path,
    mass: float = 1.0,
    response: float = 1.0,
    hz: int = 100,
    physics: int = 2000,
    period: float = 6.0,
    radius: float = 1.0,
) -> tuple[dict, dict]:
    """Collect independent checks and require a successful native PX4 startup."""
    build = json.loads(binary.with_name("manifest.json").read_text())
    with np.load(model, allow_pickle=False) as archive:
        weights = dict(archive)
    digest = tensor_digest(weights)
    official = digest == TENSOR_SHA256
    if build["npz_sha256"] is None:
        if not official:
            raise ValueError("This binary uses the upstream checkpoint")
    elif build["npz_sha256"] != sha(model):
        raise ValueError("Rebuild this binary with the selected .npz")
    report = {"build": build, "binary_sha256": sha(binary), "tensor_sha256": digest}
    with Sitl(binary, hz=hz) as px4:
        report["direct"] = direct(px4, weights, official)
        report["native_probe"] = native_probe(px4, weights)
        report["flight"], trace = flight(px4, weights, mass, response, physics, period, radius)
    if "ERROR" in px4.log or f"PX4 git-hash: {build['px4']}" not in px4.log:
        raise RuntimeError(px4.log)
    report["firmware_log"] = [
        line
        for line in px4.log.splitlines()
        if re.search(
            r"PX4 (git-hash|version)|Checkpoint test passed|Checkpoint name|"
            r"Setting force_sync_native|mode registration successful|^mc_raptor: cycle:",
            line,
        )
    ]
    report["wall_clock_timing_warnings"] = sum(
        line.startswith("WARN") and "BIAS" in line and "JITTER" in line
        for line in px4.log.splitlines()
    )
    if len(report["firmware_log"]) != 7:
        raise RuntimeError(px4.log)
    return report, trace


def main() -> None:
    """Run the checks and write the resulting report and optional trace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("outputs/px4/official/px4"))
    parser.add_argument("--model", type=Path, default=Path("release/official/raptor.npz"))
    parser.add_argument("--hz", type=int, choices=(100, 200, 400, 500), default=100)
    parser.add_argument("--physics", type=int, default=2000)
    parser.add_argument("--period", type=float, default=6.0)
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--mass", type=float, default=1.0, help="Mass multiplier")
    parser.add_argument("--response", type=float, default=1.0, help="Motor bandwidth multiplier")
    parser.add_argument("--out", type=Path)
    trace_options = parser.add_mutually_exclusive_group()
    trace_options.add_argument("--trace", type=Path)
    trace_options.add_argument(
        "--summary-only", action="store_true", help="Only save the JSON report"
    )
    args = parser.parse_args()
    if not (0 < args.mass < np.inf and 0 < args.response < np.inf):
        parser.error("Physical scale factors must be positive and finite")
    if args.physics <= 0 or args.physics % args.hz:
        parser.error("The physics clock must be divisible by the controller clock")
    report, trace = verify(
        args.binary,
        args.model,
        args.mass,
        args.response,
        args.hz,
        args.physics,
        args.period,
        args.radius,
    )
    out = args.out or args.binary.with_name("test.json")
    dest = args.trace or args.binary.with_name("trace.npz")
    out.parent.mkdir(exist_ok=True, parents=True)
    if not args.summary_only:
        dest.parent.mkdir(exist_ok=True, parents=True)
        with dest.open("wb") as stream:
            np.savez_compressed(stream, **trace)
        report["trace_sha256"] = sha(dest)
    summary = json.dumps(report, indent=2, allow_nan=False)
    out.write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
