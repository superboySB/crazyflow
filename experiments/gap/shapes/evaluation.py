"""Replay the frozen rectangle controller and rescore its exact states under all six openings."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.followup.run import teacher
from experiments.gap.run import scene
from experiments.gap.shapes import geometry as geo
from zuanfeng import physics, policy, task, vision


@jax.jit
def replay(actor: policy.Params, key: jax.Array) -> tuple:
    """Execute the original actor once. Physics has no feedback from the collision evaluator."""
    s = scene(key, 128, False)

    def step(carry: tuple, i: jax.Array) -> tuple:
        x, last, h = carry
        rgb = vision.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i])
        obs = policy._inputs(vision.features(rgb), physics.angles(x), last)
        action, h = policy._act(actor, obs, h)
        y, ticks = physics.step(x, last, action, s.disturbances[i])
        return (y, action, h), ticks

    start = (
        s.initial,
        jnp.broadcast_to(physics.NEUTRAL, (128, 4)),
        policy.empty_history(actor, 128),
    )
    _, ticks = jax.lax.scan(step, start, jnp.arange(task.N))
    states = ticks.reshape(-1, 128, 17)
    overlap = task.geometry(states, s.roll, s.half)[0]
    outcomes = tuple(geo.assess(ticks, s, k) for k in range(len(geo.SHAPES)))
    basis = task.frame(s.roll)
    coordinates = (basis @ states[..., :3, None])[..., 0]
    return overlap, coordinates, basis @ physics.rotation(states), s.roll, outcomes


def collect(first: int, batches: int, reference: Path | None) -> dict:
    """Record only the overlapping states, keeping all 128 worlds in each compiled batch."""
    actor = teacher()
    evidence = {}
    for i in range(batches):
        mask, centers, attitude, roll, outcomes = jax.device_get(
            replay(actor, jax.random.key(first + i))
        )
        assert mask.any(axis=0).all()
        t, episode = np.where(mask)
        block = dict(
            episode=i * 128 + episode,
            tick=t + 1,
            centers=centers[mask],
            rotation=attitude[mask],
            roll=roll,
        )
        for name, result in zip(geo.SHAPES, outcomes, strict=True):
            block[name + "-ok"] = result["success"]
            block[name + "-margin"] = result["margin"]
        for k, v in block.items():
            evidence.setdefault(k, []).append(v)
    data = {k: np.concatenate(v) for k, v in evidence.items()}
    return attach_reference(data, reference)


def attach_reference(data: dict, reference: Path | None) -> dict:
    """Import paired flags from the main run. Never use them to choose the scored states."""
    if reference:
        with np.load(reference) as saved:
            np.testing.assert_array_equal(saved["roll"], data["roll"])
            for name in geo.SHAPES:
                for label in ("raw-ok", "privileged-ok", "privileged-margin"):
                    key = name + "-" + label
                    data[key] = saved[key]
    return data


def tolerance(vertices: np.ndarray, n: np.ndarray) -> dict:
    """Signed support budgets for axis-wise translations and rotations at the origin."""
    h = (vertices * n).sum(1)
    m = h - np.abs(n) @ np.array([0.07, 0.02])
    allowed = (m[:, None] / np.maximum(1e-15, np.abs(n))).min(0)
    ratio = (0.07 + allowed[0]) / (np.sqrt(2) * 0.07)
    # A square horizontal footprint has equivalent yaw angles modulo 90 degrees.
    yaw = 45.0 - np.rad2deg(np.arccos(min(ratio, 1.0)))

    # Roll about local x only. Find the first failing orientation in each direction.
    def ok(angle: float) -> bool:
        c, s = np.cos(angle), np.sin(angle)
        return bool((h > np.abs(n @ np.array([[c, -s], [s, c]])) @ np.array([0.07, 0.02])).all())

    tilts = []
    for direction in (-1.0, 1.0):
        a, b = 0.0, np.pi / 4
        assert ok(a) and not ok(direction * b)
        for _ in range(40):
            mid = (a + b) / 2
            if ok(direction * mid):
                a = mid
            else:
                b = mid
        tilts.append(np.rad2deg(a))
    return dict(
        center_margin_mm=float(1e3 * m.min()),
        u_mm=float(1e3 * allowed[0]),
        v_mm=float(1e3 * allowed[1]),
        yaw_deg=float(yaw),
        roll_deg=float(min(tilts)),
    )


def diagnose(data: dict) -> dict:
    """Evaluate one-factor geometric interventions on identical overlap times."""
    idx = data["episode"]
    count = len(data["roll"])
    c = data["centers"][:, 1:].astype(float)
    R = data["rotation"].astype(float)
    D = np.array([0.07, 0.07, 0.02])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    no_yaw = R.copy()
    no_yaw[:, 0, :] = np.cos(yaw[:, None]) * R[:, 0, :] + np.sin(yaw[:, None]) * R[:, 1, :]
    no_yaw[:, 1, :] = np.cos(yaw[:, None]) * R[:, 1, :] - np.sin(yaw[:, None]) * R[:, 0, :]

    def per_flight_min(values: np.ndarray) -> np.ndarray:
        out = np.full(count, np.inf)
        np.minimum.at(out, idx, values)
        return out

    def peak_stats(values: np.ndarray) -> list[float]:
        return np.percentile(-per_flight_min(-abs(values)), [5, 50, 95]).tolist()

    result = dict(
        n=count,
        overlap_samples=len(idx),
        peak_abs_percentiles_5_50_95={
            "u_mm": peak_stats(c[:, 0] * 1000),
            "v_mm": peak_stats(c[:, 1] * 1000),
            "yaw_deg": peak_stats(np.rad2deg(yaw)),
            "pitch_deg": peak_stats(np.rad2deg(np.arcsin(np.clip(-R[:, 2, 0], -1.0, 1.0)))),
            "roll_deg": peak_stats(np.rad2deg(np.arctan2(R[:, 2, 1], R[:, 2, 2]))),
        },
        profiles={},
    )
    half = jnp.array([task.WIDTH / 2, task.HEIGHT / 2])
    for shape, name in enumerate(geo.SHAPES):
        vertices = np.asarray(geo.vertices(half, shape), dtype=float)
        e = np.roll(vertices, -1, axis=0) - vertices
        n = np.stack([e[:, 1], -e[:, 0]], -1) / np.linalg.norm(e, axis=1)[:, None]

        def clearance(center: np.ndarray, rot: np.ndarray) -> np.ndarray:
            support = np.abs(n @ rot[..., 1:, :]) @ D
            slack = (vertices * n).sum(1) - center @ n.T - support
            return per_flight_min(slack.min(1))

        aligned = np.eye(3)
        perfectly_centered = np.zeros_like(c)
        measures = {
            "observed": clearance(c, R),
            "u_reset": clearance(c * [0.0, 1.0], R),
            "v_reset": clearance(c * [1.0, 0.0], R),
            "both_reset": clearance(perfectly_centered, R),
            "attitude_reset": clearance(c, aligned),
            "heading_reset": clearance(c, no_yaw),
            "u_only": clearance(c * [1.0, 0.0], aligned),
            "v_only": clearance(c * [0.0, 1.0], aligned),
            "all_reset": clearance(perfectly_centered, aligned),
        }
        measured = measures["observed"]
        np.testing.assert_allclose(measured, data[name + "-margin"], rtol=0, atol=0.0001)
        info = dict(
            tolerance=tolerance(vertices, n),
            max_numeric_error_mm=float(1e3 * np.max(abs(measured - data[name + "-margin"]))),
            threshold_flips=int(((measured > 0.0) != (data[name + "-margin"] > 0.0)).sum()),
            replay_success=int(data[name + "-ok"].sum()),
            positive_clearances={k: int((v > 0.0).sum()) for k, v in measures.items()},
            median_margin_mm={k: float(1e3 * np.median(v)) for k, v in measures.items()},
        )
        if name + "-privileged-ok" in data:
            # Main evaluation conditions share the simulator, initial seeds, and actor.
            raw = data[name + "-raw-ok"]
            reference = data[name + "-privileged-ok"]
            rectangular = data["rectangle-privileged-ok"]
            info["main"] = dict(
                raw=int(raw.sum()),
                rectangular_camera=int(reference.sum()),
                physical_difference=int(reference.sum()) - int(rectangular.sum()),
                visual_difference=int(raw.sum()) - int(reference.sum()),
                normal_wins=int((raw & ~reference).sum()),
                normal_losses=int((~raw & reference).sum()),
                flips_on_replay=int((data[name + "-ok"] != reference).sum()),
                replay_max_change_mm=float(
                    1000 * np.max(abs(data[name + "-margin"] - data[name + "-privileged-margin"]))
                ),
            )
        result["profiles"][name] = info
    return result


def main() -> None:
    """Collect a fresh replay or audit an existing one and report the geometric interventions."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reference", type=Path, help="Optional archived main-run episodes.npz")
    p.add_argument(
        "--trace", type=Path, help="Read an existing overlap trace instead of flying again"
    )
    p.add_argument("--first", type=int, default=915110)
    p.add_argument("--batches", type=int, default=16)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    if a.trace:
        with np.load(a.trace) as f:
            data = attach_reference(dict(f), a.reference)
    else:
        data = collect(a.first, a.batches, a.reference)
        data["keys"] = np.repeat(np.arange(a.first, a.first + a.batches), 128)
    if not a.trace or a.reference:
        np.savez_compressed(a.out / "overlap.npz", **data)
    result = diagnose(data)
    (a.out / "diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
