"""Compose two scored MuJoCo movies at the same times into a 2.4x GIF preview."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw

from .play import BG, GOLD, INK, MINT, PANEL, SOFT, text


def views(path):
    stream = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        meta = next(stream)
        if meta["size"] != (1440, 900) or meta["fps"] != 25:
            raise ValueError("Expected a 25 fps FlightBench recording")
        for i, raw in enumerate(stream):
            if i % 6 == 0:
                view = Image.frombytes("RGB", meta["size"], raw).crop((24, 88, 1016, 748))
                yield view.resize((434, 289), Image.Resampling.LANCZOS)
    finally:
        stream.close()


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/movies"))
    p.add_argument("--scores", type=Path, default=Path("outputs/shifts"))
    args = p.parse_args(argv)
    data = json.loads((args.scores / "scores.json").read_text())
    canvas = Image.new("RGB", (906, 408), BG)
    draw = ImageDraw.Draw(canvas)
    text(draw, 14, 13, "FlightBench   /   MAZE-HIGH", 18, INK, True)
    text(draw, 892, 15, "MPC    /    80 MS COMMAND DELAY    /    2.4x", 14, SOFT, True, "rt")
    films = []
    for i, (key, label, color) in enumerate(
        [("lag80", "No compensation", GOLD), ("lag80pred", "One-step prediction", MINT)]
    ):
        x = 13 + i * 446
        text(draw, x, 49, label, 15, color, True)
        draw.rectangle((x, 360, x + 434, 397), fill=PANEL)
        n = data["counts"][key] * 8
        count = round(data["results"]["mpc"][key]["success"] * n)
        text(draw, x + 9, 371, "ALL COURSES    /    SUCCESS", 12, SOFT, True)
        text(draw, x + 425, 369, f"{count} / {n} flights", 14, color, True, "rt")
        films.append(views(args.out / f"mpc-{key}-maze-high.mp4"))
    frames = []
    while True:
        pair = [next(v, None) for v in films]
        if not any(pair):
            break
        # Preserve the final frame once the shorter episode has terminated.
        for i, view in enumerate(pair):
            if view:
                canvas.paste(view, (13 + i * 446, 71))
        frames.append(canvas.copy())
    path = args.out / "delay.gif"
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[100] * (len(frames) - 1) + [900],
    )
    print(path)
