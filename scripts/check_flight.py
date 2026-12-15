"""Check flight directions and track the released 4 Hz ScaleNav expert actions."""

import argparse
import json
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

from scale_nav.data import load_episodes
from scale_nav.flight import CONTROL_HZ, PHYSICS_HZ, POLICY_HZ, TICKS, Flight
from scale_nav.geometry import habitat_poses, realized, wrap


def check_directions(flight):
    cases = []
    for yaw in (0, np.pi / 2, -np.pi / 2):
        for axis, action in enumerate(np.eye(3) * 0.1):
            start = flight.reset([0, 0, 0.55, yaw])
            trace = flight.step(action)
            delta = realized(start, trace[-1])
            if trace.shape != (TICKS, 4) or flight.sim.data.core.steps.item() != TICKS:
                raise RuntimeError("Incorrect number of physics steps")
            if delta[axis] <= 0 or np.max(np.abs(np.delete(delta, axis))) >= 0.002:
                raise RuntimeError(f"Wrong action direction for {yaw=}, {action=}, {delta=}")
            cases.append({"yaw": yaw, "command": action.tolist(), "realized": delta.tolist()})
    return cases


def track(flight, episode):
    reference = habitat_poses(episode.body_positions, episode.quats)
    start = flight.reset(reference[0])
    initial_error = np.linalg.norm(start[:3] - reference[0, :3])
    if initial_error > 1e-5 or abs(wrap(start[3] - reference[0, 3])) > 1e-5:
        raise RuntimeError(f"Failed to initialize {episode.episode_id}")
    begin = perf_counter()
    trace = np.stack([flight.step(a) for a in episode.actions])
    elapsed = perf_counter() - begin
    actual = np.vstack((start, trace[:, -1]))
    error = actual[1:] - reference[1:]
    measured = np.stack([realized(a, b) for a, b in pairwise(actual)])
    samples = {
        "planar_m": np.linalg.norm(error[:, :2], axis=1),
        "height_m": np.abs(trace[:, :, 2] - reference[0, 2]).ravel(),
        "yaw_rad": np.abs(wrap(error[:, 3])),
        "local_translation_m": np.linalg.norm(measured[:, :2] - episode.actions[:, :2], axis=1),
    }
    info = {
        "episode_id": episode.episode_id,
        "steps": len(episode.actions),
        "initial_error_m": float(initial_error),
        "step_time_s_total": elapsed,
        **summarize(samples),
    }
    return info, samples, reference, actual, trace


def summarize(samples):
    stats = {name: float(np.percentile(values, 95)) for name, values in samples.items()}
    return {"p95": stats, "passed": stats["planar_m"] <= 0.15 and stats["height_m"] <= 0.05}


def draw_video(writer, index, episode, reference, actual):
    from PIL import Image, ImageDraw, ImageFont

    xy = np.vstack((reference[:, :2], actual[:, :2]))
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    scale = min(810, 385) / max(np.ptp(xy, axis=0).max(), 1.0)
    xy = (xy - center) * [scale, -scale] + [480, 290]
    ref, act = np.split(xy, 2)
    font = ImageFont.load_default(size=21)
    for i in range(len(reference)):
        canvas = Image.new("RGB", (960, 560), "#101b2d")
        draw = ImageDraw.Draw(canvas)
        draw.text((30, 18), f"{index:02}  {episode.instruction}", "#ffffff", font)
        draw.text((30, 49), "Expert reference", "#71cfc2", font)
        draw.text((249, 49), "Crazyflow", "#ffb962", font)
        draw.line(list(map(tuple, ref)), "#335067", width=3)
        for path, poses, color, width in (
            (ref, reference, "#71cfc2", 9),
            (act, actual, "#ffb962", 3),
        ):
            x, y = path[i]
            yaw = poses[i, 3]
            if i:
                draw.line(list(map(tuple, path[: i + 1])), color, width=width)
            draw.ellipse((x - width, y - width, x + width, y + width), color)
            draw.line(
                (x, y, x + 26 * np.cos(yaw), y - 26 * np.sin(yaw)), color, width=max(width, 3)
            )
        dist = np.linalg.norm(actual[i, :2] - reference[i, :2])
        label = f"t = {i / POLICY_HZ:.2f} s      XY error {dist:.3f} m      Altitude {actual[i, 2]:.3f} m"
        draw.text((30, 509), label, "#ffffff", font)
        writer.append_data(np.asarray(canvas))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Path to ScaleNav checkout")
    parser.add_argument("--device", default="gpu", choices=("gpu", "cpu"))
    parser.add_argument("--subset", default="smoke", choices=("smoke", "full"))
    parser.add_argument("--split", default="all", choices=("all", "train", "val"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true", help="Render a top-down diagnostic MP4")
    args = parser.parse_args()
    episodes = load_episodes(args.root, subset=args.subset, split=args.split)
    if not episodes:
        parser.error("No demonstrations in that subset and split")
    args.output.mkdir(parents=True, exist_ok=True)
    flight = Flight(args.device)
    report = {
        "device": flight.sim.device.device_kind,
        "subset": args.subset,
        "split": args.split,
        "frequencies_hz": [PHYSICS_HZ, CONTROL_HZ, POLICY_HZ],
        "directions": check_directions(flight),
        "episodes": [],
    }
    samples = []
    writer = None
    if args.video:
        import imageio.v2 as imageio

        writer = imageio.get_writer(args.output / "tracking.mp4", fps=POLICY_HZ, codec="libx264")
    try:
        for index, episode in enumerate(episodes, 1):
            info, errors, reference, actual, trace = track(flight, episode)
            report["episodes"].append(info)
            samples.append(errors)
            if args.subset == "smoke":
                np.savez_compressed(
                    args.output / f"trajectory_{index}.npz",
                    reference=reference,
                    actual=actual,
                    trace=trace,
                    action=episode.actions,
                )
            if writer is not None:
                draw_video(writer, index, episode, reference, actual)
    finally:
        if writer is not None:
            writer.close()
        flight.sim.close()
    details = report["episodes"]
    summary = summarize({k: np.concatenate([s[k] for s in samples]) for k in samples[0]})
    summary["episodes"] = len(details)
    summary["episodes_passed"] = sum(row["passed"] for row in details)
    summary["steps"] = sum(row["steps"] for row in details)
    seconds = sum(row["step_time_s_total"] for row in details)
    summary["mean_step_ms"] = 1000 * seconds / summary["steps"]
    report["summary"] = summary
    (args.output / "controller_tracking.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    if not summary["passed"] or summary["episodes_passed"] != len(details):
        raise SystemExit("Controller tracking tolerance exceeded")


if __name__ == "__main__":
    main()
