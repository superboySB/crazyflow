"""Diagnose approach pitch and visible LED signal on each policy's unmodified analytic flights."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.run import SOURCE, scene
from zuanfeng import bundle, physics, policy, task, vision

from .study import ROI, record


@jax.jit
def measure(actor: dict, key: jax.Array) -> tuple:
    """Measure exposure after rollout, without altering the actor's inputs."""
    s = scene(key, 128, False)
    tr = record(actor, s, jnp.bool_(False))[0]
    passed = task.assess(tr.ticks, s)["success"]
    overlap = task.geometry(tr.ticks.reshape((-1, 128, 17)), s.roll, s.half)[0]
    first = jnp.where(overlap.any(0), 1 + overlap.argmax(0), -1)
    poses = jnp.concatenate((s.initial[None], tr.ticks[:-1, -1]), 0)
    pitch = jnp.rad2deg(physics.angles(poses)[..., 1])

    def signal(i: jax.Array) -> tuple:
        x = poses[i]
        rgb = vision.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i])
        weight = jax.nn.relu(0.45 * rgb[..., 1] + 0.55 * rgb[..., 2] - 0.5 * rgb[..., 0] - 0.015)
        total = weight.sum((1, 2))
        visible = jnp.where(ROI[None], weight, 0.0).sum((1, 2))
        return total, visible

    full, visible = jax.lax.map(signal, jnp.arange(task.N))
    return passed, first, pitch.T, full.T, visible.T


def summarize(rows: tuple) -> dict:
    """Summarize decisions that can still affect the first wall overlap."""
    passed, first, pitch, full, visible = rows
    before = physics.TICKS * np.arange(task.N) + physics.DELAY < first[:, None]
    eligible = before & (full > 0.0)
    retained = np.divide(visible, full, out=np.ones_like(full), where=eligible)
    issue = eligible & (retained < 0.9)
    blackout = eligible & (visible == 0.0)
    partial = issue & ~blackout
    recovered = eligible & np.maximum.accumulate(issue, axis=1) & (retained >= 0.99)
    count = before.sum(1)
    peak = np.where(before, abs(pitch), 0.0).max(1)
    return {
        "episodes": len(first),
        "success": int(passed.sum()),
        "no_overlap": int((first < 0).sum()),
        "median_usable_decisions": float(np.median(count[count > 0])) if np.any(count) else None,
        "median_peak_abs_pitch_deg": float(np.median(peak[count > 0])) if np.any(count) else None,
        "peak_pitch_exceeds_20deg": int((peak > 20.0).sum()),
        "decisions_with_wide_signal": int(eligible.sum()),
        "partial_loss_above_10pct": int(partial.sum()),
        "blackout_frames": int(blackout.sum()),
        "mean_visible_fraction": float(retained[eligible].mean()) if eligible.any() else None,
        "flights_with_partial_loss_above_10pct": int(partial.any(1).sum()),
        "flights_with_blackout": int(blackout.any(1).sum()),
        "flights_recovered_to_99pct": int(recovered.any(1).sum()),
        "flights_with_loss_above_10pct": int(issue.any(1).sum()),
        "median_first_loss_ms": float(np.median(issue.argmax(1)[issue.any(1)]) * 1000 * physics.DT)
        if issue.any()
        else None,
    }


def main() -> None:
    """Verify agreement with archived task outcomes and report trajectory-level diagnostics."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    cfg = json.loads((args.folder / "settings.json").read_text())
    tags = ["initial", *[f"{s}-{a}" for s in cfg["seeds"] for a in cfg["arms"]]]
    result = {}
    for tag in tags:
        actor = (
            jax.tree.map(jnp.asarray, bundle.extract(SOURCE, 3))
            if tag == "initial"
            else policy.load_policy(args.folder / f"{tag}.npz")
        )
        rows = [
            jax.device_get(measure(actor, jax.random.key(cfg["eval_seed"] + i)))
            for i in range(cfg["eval_batches"])
        ]
        data = tuple(np.concatenate(v) for v in zip(*rows, strict=True))
        with np.load(args.folder / f"{tag}-roi.npz") as archive:
            np.testing.assert_array_equal(data[0], archive["success"])
        result[tag] = summarize(data)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
