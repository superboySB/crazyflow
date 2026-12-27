"""Compose official and trained PX4 mc_raptor flights around a JAX CTBR baseline."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import Trace, load
from .movie import render


def motor_actions(motors: np.ndarray, action: np.ndarray, stamps: np.ndarray) -> np.ndarray:
    """Cross-check each actuator_motors readback in Crazyflow rotor order."""
    if stamps.shape != (len(action),) or not np.all(np.diff(stamps) > 0):
        raise ValueError("Expected strictly increasing uORB timestamps")
    if motors.shape != (len(action), 4) or not np.all((0 <= motors) & (motors <= 1)):
        raise ValueError("Invalid PX4 actuator_motors record")
    readback = 2 * motors[:, [0, 3, 1, 2]] - 1
    if not np.array_equal(readback, action):
        raise ValueError("uORB motor order or action mismatch")
    return readback


def native(folder: Path, base: Trace, params: dict) -> dict:
    """Read one nominal 100 Hz flight and reconstruct only its motor command and TV."""
    from raptor import plant

    file = folder / "trace.npz"
    report = json.loads((folder / "test.json").read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest() != report["trace_sha256"]:
        raise ValueError("PX4 trace does not match its report")
    expected = dict(
        backend="mc_raptor",
        steps=1800,
        period_s=6.0,
        radius_m=1.0,
        complete=1,
        control_hz=100,
        physics_hz=2000,
        mass_scale=1.0,
        response_scale=1.0,
        warmup_seconds=6,
    )
    flight = report["flight"]
    if any(flight[key] != value for key, value in expected.items()):
        raise ValueError("Expected nominal 100 Hz mc_raptor and 2 kHz physics")
    with np.load(file, allow_pickle=False) as a:
        if not a["valid"].all() or a["stop_tick"] != 36000 or a["failure_code"] != 0:
            raise ValueError("Expected two complete laps in the nominal firmware recording")
        act = motor_actions(a["actuator_motors"], a["action"], a["uorb_sample_us"])
        if not np.allclose(a["time"], base.time, rtol=0, atol=2e-6):
            raise ValueError("SITL and CTBR use different timestamps")
        data = {key: a[key].astype(float) for key in ("pos", "rpm", "quat", "target")}
    cmd = np.asarray(plant.rpm(params, act), dtype=float)
    lower, upper = plant.limits(params)
    # At 100 Hz the four commands are held between two consecutive PX4 samples.
    # Start with the change crossing the 6.00 s boundary, as in evaluate.fly.
    increments = np.abs(np.diff(cmd, axis=0, prepend=cmd[:1])).mean(axis=1) / float(upper - lower)
    data["tv"] = np.where(base.score, increments, 0.0).cumsum()
    if abs(data["tv"][-1] / 12 - flight["mean_tv_per_s"]) > 1e-6:
        raise ValueError("Reconstructed RPM variation differs from the firmware report")
    data["cmd"] = cmd
    rmse = np.linalg.norm((data["pos"] - data["target"])[base.score]) / np.sqrt(base.score.sum())
    if abs(rmse - flight["rms_3d_m"]) > 1e-6:
        raise ValueError("SITL position errors do not match the report")
    return data


def comparison(root: Path, firmware: Path | None = None) -> Trace:
    """Keep each source's own recorded positions, attitudes, motor states and targets."""
    from raptor import plant

    base = next(h for h in load(root / "traces.npz") if h.name == "nominal")
    j = base.methods.index("CTBR")
    p, _ = plant.load()
    if not np.allclose(base.time, np.arange(1800) / 100, rtol=0, atol=2e-6):
        raise ValueError("Expected the standard 18 second recording")
    if (base.start, base.end) != (600, 1799) or not base.valid[j].all():
        raise ValueError("Invalid nominal baseline or score interval")
    if not np.isclose(base.rpm_max, float(plant.limits(p)[1])):
        raise ValueError("Inconsistent vehicle RPM limit")
    folder = firmware or root / "sitl"
    a, b = (native(folder / name, base, p) for name in ("official", "trained"))
    traces = {
        key: np.stack([a[key], getattr(base, key)[j], b[key]])
        for key in ("pos", "quat", "rpm", "cmd", "tv")
    }
    h = Trace(
        name="sitl",
        title="PX4 SITL   /   100 Hz   •   CTBR reference in JAX",
        methods=["PX4 · RAPTOR", "CTBR · JAX", "PX4 · Trained"],
        time=base.time,
        target=base.target,
        score=base.score,
        rpm_max=base.rpm_max,
        method_targets=np.stack([a["target"], base.target, b["target"]]),
        valid=np.ones((3, len(base.time)), bool),
        **traces,
    )
    h.validate()
    return h


def main() -> None:
    """Render the firmware comparison without launching a new SITL process."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=Path("release"))
    cli.add_argument(
        "--firmware", type=Path, help="Override the official/ and trained/ archive root"
    )
    cli.add_argument("--out", type=Path, default=Path("outputs/videos/sitl.mp4"))
    args = cli.parse_args()
    # Keep the multithreaded JAX runtime out of the process that launches FFmpeg.
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as worker:
        h = worker.submit(comparison, args.input, args.firmware).result()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(args.out, flush=True)
    render(h, args.out, False, [0, 1, 2])


if __name__ == "__main__":
    main()
