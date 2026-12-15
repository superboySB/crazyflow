"""Compare open-loop ScaleNav HTTP replay, a fresh reset, and the official one-image CLI."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scale_nav.teacher import ScaleNavTeacher, episode_seed


def read_frames(episode, count):
    reader = cv2.VideoCapture(str(episode / "video.mp4"))
    try:
        frames = []
        for _ in range(count):
            ok, bgr = reader.read()
            if not ok:
                raise ValueError(f"Missing frame {len(frames)} in {episode}")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        reader.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episode", type=Path, required=True, help="Replay directory containing source.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8620")
    parser.add_argument("--steps", type=int, default=18)
    parser.add_argument(
        "--models", type=Path, help="Run the official CLI too. Allocate a separate GPU."
    )
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.episode / "source.json").read_text())
    actions = np.load(args.episode / "actions.npy", allow_pickle=False)
    count = min(len(actions), args.steps)
    if count < 9:
        parser.error("Need a full nine-action chunk")
    frames = read_frames(args.episode, count)
    prompt = source["instruction"]
    seed = episode_seed(source["scene"], source["key"])
    image = output / "initial.png"
    Image.fromarray(frames[0]).save(image)
    if args.models:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "awm.cli",
                "infer",
                "--checkpoint",
                args.models / "ScaleNav",
                "--base-model",
                args.models / "Wan2.2-TI2V-5B",
                "--memory-mode",
                "model_full_load",
                "--image",
                image,
                "--prompt",
                prompt,
                "--seed",
                str(seed),
                "--output",
                output,
            ],
            check=True,
        )

    teacher = ScaleNavTeacher(args.url)
    begin = perf_counter()
    teacher.reset(prompt, seed=seed)
    reset_s = perf_counter() - begin
    deltas, seconds = [], []
    for rgb in frames:
        begin = perf_counter()
        decision = teacher.act(rgb)
        seconds.append(perf_counter() - begin)
        if decision.stop:
            break
        deltas.append(decision.delta)
        if decision.stop_after_action:
            break
    if len(deltas) < 9:
        raise ValueError("Model stopped before the first evaluation window")
    teacher.reset(prompt, seed=seed)
    repeat = teacher.act(frames[0]).delta
    raw = np.asarray(deltas)
    result = {
        "episode": source["key"],
        "seed": seed,
        "reset_s": reset_s,
        "act_s": seconds,
        "expert_replay_mae_m_m_rad": np.abs(raw - actions[: len(raw)]).mean(0).tolist(),
        "stop": decision.stop or decision.stop_after_action,
        "delta_m_m_rad": raw.tolist(),
        "reset_max_abs": float(np.max(np.abs(raw[0] - repeat))),
    }
    if args.models:
        official = np.load(output / "initial_trajectory.npy", allow_pickle=False)
        if official.shape != (9, 3):
            raise ValueError(f"Unexpected single-image action shape {official.shape}")
        result["cli_max_abs_m_m_rad"] = np.max(np.abs(official - raw[:9]), axis=0).tolist()
    report = json.dumps(result, allow_nan=False, indent=2)
    (output / "teacher_bridge_report.json").write_text(report + "\n")
    print(report)
    np.testing.assert_allclose(raw[0], repeat, atol=1e-6)


if __name__ == "__main__":
    main()
