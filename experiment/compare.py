"""Synchronized original wrist cameras, keeping each completed trajectory frozen."""

import argparse
import json
from pathlib import Path

import cv2
import imageio_ffmpeg as ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from .movie import GREEN, INK, ORANGE, PAPER, font


def record(folder):
    trace = sorted(folder.glob("attempt-*.npz"))[-1]
    with np.load(trace, allow_pickle=False) as history:
        error = 1000 * np.linalg.norm(history["action"][:, :3] - history["position"], axis=1)
    video = cv2.VideoCapture(str(folder / "episode_000/video.mp4"))
    steps = json.loads((folder / "attempts.json").read_text())["steps"]
    meta = json.loads((folder / "episode_000/metrics.json").read_text())
    assert len(error) == steps[-1] == int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    return dict(video=video, error=error, steps=steps, success=meta["success"])


def compare(args):
    runs = [
        record(args.root / f"pure-{m}-peg-{args.seed}") for m in ("official", "fixed", "learned")
    ]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    stream = ffmpeg.write_frames(
        str(args.out),
        (1440, 672),
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-threads", "3", "-crf", "18", "-movflags", "+faststart"],
    )
    stream.send(None)
    heading, label, text = font(31, True), font(22, True), font(18)
    size = max(len(r["error"]) for r in runs)
    for step in range(size):
        for trial in runs:
            if step < len(trial["error"]):
                ok, frame = trial["video"].read()
                if not ok:
                    raise RuntimeError(f"Missing wrist frame {step}")
                trial["img"] = Image.fromarray(cv2.resize(frame, (448, 336))[:, :, ::-1])
        if step % 2 == 0 and step < size - 1:
            continue
        page = Image.new("RGB", (1440, 672), PAPER)
        d = ImageDraw.Draw(page)
        d.text((20, 18), "UMI-on-Air    /    Inserting the peg in gusts", font=heading, fill=INK)
        d.text(
            (21, 67),
            f"Diffusion policy    /    Seed {args.seed}    /    Wrist cameras at 1×    /    Finished views hold their last frame",
            font=text,
            fill=INK,
        )
        d.text((1416, 20), f"{(step + 1) * 0.02:.2f} s", font=heading, fill=INK, anchor="ra")
        for i, (trial, method) in enumerate(
            zip(runs, ["Original MPC", "Fixed gain", "Learned compensation"], strict=True)
        ):
            x = 16 + i * 480
            d.text((x + 4, 122), method, font=label, fill=INK)
            page.paste(trial["img"], (x, 165))
            count = len(trial["error"])
            n = min(step + 1, count)
            done = n == count
            status = ("Success" if trial["success"] else "Failed") if done else "Flying"
            color = GREEN if done and trial["success"] else ORANGE if done else INK
            d.text((x + 4, 523), f"{status}    /    {n * 0.02:.2f} s", font=label, fill=color)
            d.text(
                (x + 4, 566),
                f"Mean tracking distance    {trial['error'][:n].mean():.2f} mm",
                font=text,
                fill=INK,
            )
            d.text(
                (x + 4, 599),
                f"Attempt {len(trial['steps'])}   /   {trial['steps'].count(0)} zero-step reset(s)",
                font=text,
                fill=INK,
            )
            d.line((x + 4, 637, x + 444, 637), fill="#c6d3d5", width=5)
            d.line((x + 4, 637, x + 4 + int(440 * n / size), 637), fill=color, width=5)
        if step == min(1001, size - 1):
            page.save(args.out.with_suffix(".png"))
        stream.send(np.ascontiguousarray(page))
    for trial in runs:
        trial["video"].release()
    stream.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("outputs/runs"))
    p.add_argument("--seed", type=int, default=7291)
    p.add_argument("--out", type=Path, default=Path("outputs/videos/peg-comparison.mp4"))
    compare(p.parse_args())
