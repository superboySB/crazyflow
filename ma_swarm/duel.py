"""Synchronized, four-policy MuJoCo replay of recorded Crazyflow state trajectories."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from . import movie as mv
from .movie import ALARM, COLORS, GOOD, MUTED, PANEL, PAPER, WHITE, mujoco, text

SIZE = (1792, 1280)
BOARD = (560, 548)
INSET = (260, 146)
SUITES = {"nominal": "Nominal", "wind": "Wind", "stress": "Stress"}
LINE = "#37485E"
CHIP = "#26394C"


def canvas(suite: str, elapsed: float, duration: float) -> Image.Image:
    """Share a clock, replay legend and safety thresholds across the four views."""
    image = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(image)
    text(draw, 24, 41, "Four-drone swap", 37, bold=True)
    text(draw, 407, 41, SUITES[suite], 32, MUTED)
    text(draw, 1768, 41, f"{elapsed:.2f} s  /  {duration:g} s", 30, bold=True, anchor="rm")
    draw.line((24, 78, 1768, 78), fill=LINE, width=4)
    draw.line((24, 78, 24 + 1744 * elapsed / duration, 78), fill=GOOD, width=4)

    for a in range(0, 360, 60):
        draw.arc(mv.rect(38, 1246, 12), a, a + 44, fill=WHITE, width=2)
    text(draw, 63, 1246, f"Goal radius {mv.GOAL:.2f} m", 21, MUTED)
    draw.rounded_rectangle(mv.rect(322, 1246, 13), radius=5, outline=ALARM, width=2)
    draw.rectangle(mv.rect(322, 1246, 7), fill="#CE5938")
    text(draw, 348, 1246, f"Pillar gap ≥ {mv.GAP:.2f} m", 21, MUTED)
    text(draw, 633, 1246, f"Pair distance ≥ {mv.PAIR:.2f} m", 21, MUTED)
    text(draw, 957, 1246, "Safety checked at 500 Hz", 21, MUTED)
    text(draw, 1768, 1246, "Crazyflow   /   cf21B_500   /   MuJoCo", 20, MUTED, anchor="rm")
    return image


def dashboard(
    method: str,
    pos: np.ndarray,
    boxes: np.ndarray,
    goals: np.ndarray,
    breach: bool,
    final: bool,
    follow: Image.Image,
) -> Image.Image:
    """Keep the safety flag latched while showing current 50 Hz sample distances."""
    panel = Image.new("RGB", (300, BOARD[1]), PANEL)
    draw = ImageDraw.Draw(panel)
    xy = pos[:, :2]
    i, j = np.triu_indices(4, 1)
    nearest = np.linalg.norm(xy[i] - xy[j], axis=-1).min()
    outside = np.maximum(np.abs(xy[:, None] - boxes) - mv.PILLAR, 0)
    gap = np.linalg.norm(outside, axis=-1).min()
    errors = np.linalg.norm(xy - goals, axis=-1)
    reached = errors <= mv.GOAL
    count = int(reached.sum())
    text(draw, 20, 34, method, 30, bold=True)
    if breach:
        status, color = "Limit crossed", ALARM
    elif final:
        status, color = ("Success", GOOD) if count == 4 else ("Missed goal", ALARM)
    else:
        status, color = "Within limits", GOOD
    draw.ellipse(mv.rect(29, 78, 8), fill=color)
    text(draw, 50, 78, status, 23, color, True)

    draw.line((20, 108, 280, 108), fill=LINE, width=2)
    text(draw, 20, 142, "At goal", 22)
    text(draw, 280, 142, f"{count} / 4", 27, GOOD if count == 4 else WHITE, True, "rm")
    for a, color in enumerate(COLORS):
        x = 20 + a * 67
        draw.rounded_rectangle(
            (x, 170, x + 58, 207),
            radius=7,
            fill=color if reached[a] else CHIP,
            outline=color,
            width=2,
        )
        text(draw, x + 29, 189, "ABCD"[a], 23, PAPER if reached[a] else color, True, "mm")

    for row, (name, value, ok) in enumerate(
        [
            ("Max error", errors.max(), count == 4),
            ("Closest pair", nearest, nearest >= mv.PAIR),
            ("Pillar gap", gap, gap >= mv.GAP),
        ]
    ):
        y = 247 + row * 46
        text(draw, 20, y, name, 21, MUTED)
        ink = WHITE if ok or row == 0 else ALARM
        text(draw, 280, y, f"{value:.3f} m", 21, ink, True, "rm")

    panel.paste(follow, (20, 382))
    draw.rounded_rectangle((27, 390, 65, 418), radius=5, fill=PAPER)
    text(draw, 46, 404, "A", 19, COLORS[0], True, "mm")
    text(draw, 269, 511, f"z {pos[0, 2]:.2f} m", 16, WHITE, True, "rm", 2)
    return panel


def render(trace: np.lib.npyio.NpzFile, s: int, path: Path) -> None:
    """Render each 50 Hz recording at 25 fps with all methods on the same physical clock."""
    pos, quat = trace["pos"][s], trace["quat"][s]
    boxes, goals = trace["boxes"][s], trace["goals"][s]
    methods, suite = trace["methods"], str(trace["names"][s])
    dt = float(trace["dt"])
    n = pos.shape[1] - 1
    if (
        pos.shape != (4, n + 1, 4, 3)
        or quat.shape != (4, n + 1, 4, 4)
        or boxes.shape != (5, 2)
        or goals.shape != (4, 2)
        or trace["violation"][s].shape != (4, n + 1)
        or methods.shape != (4,)
        or len(set(methods)) != 4
    ):
        raise ValueError("Expected four methods, four drones, five pillars and aligned flags")
    if n < 2 or n % 2 or not np.isclose(dt, 0.02):
        raise ValueError("Expected the initial pose followed by an even number of 50 Hz steps")
    if not all(np.isfinite(a).all() for a in (pos, quat, boxes, goals)):
        raise ValueError("Non-finite pose or scene geometry")
    # Check every 20 ms interval before subsampling, including flags between movie frames.
    breached = np.logical_or.accumulate(trace["violation"][s], axis=1)
    qpos = np.concatenate((pos, quat[..., [3, 0, 1, 2]]), axis=-1)
    model = mv.scene(boxes)
    data = mujoco.MjData(model)
    overhead = mv.camera([0, 0, 1], 7, 90, -90, True)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        SIZE,
        fps=1 / (2 * dt),
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-threads", "4", "-preset", "fast", "-crf", "17", "-movflags", "+faststart"],
        quality=None,
    )
    writer.send(None)
    try:
        with (
            mujoco.Renderer(model, height=mv.MAP_H, width=mv.MAP_W) as wide,
            mujoco.Renderer(model, height=INSET[1], width=INSET[0]) as close,
        ):
            for k in range(0, n + 1, 2):
                frame = canvas(suite, k * dt, n * dt)
                for m, method in enumerate(methods):
                    x, y = 24 + (m % 2) * 884, 96 + (m // 2) * 568
                    data.qpos[:] = qpos[m, k].ravel()
                    mujoco.mj_forward(model, data)
                    model.vis.global_.fovy = mv.SPAN
                    wide.update_scene(data, camera=overhead)
                    board = Image.fromarray(wide.render())
                    mv.overlays(board, pos[m, : k + 1], goals, boxes)
                    frame.paste(board.resize(BOARD, Image.Resampling.LANCZOS), (x, y))
                    model.vis.global_.fovy = 42
                    close.update_scene(data, camera=mv.camera(pos[m, k, 0], 0.29, 55, -40))
                    info = dashboard(
                        str(method),
                        pos[m, k],
                        boxes,
                        goals,
                        breached[m, k],
                        k == n,
                        Image.fromarray(close.render()),
                    )
                    frame.paste(info, (x + BOARD[0], y))
                writer.send(frame.tobytes())
    finally:
        writer.close()


def main() -> None:
    """Select a single scenario or render every recording, with one nominal GIF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/super/traces.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/super/movies"))
    parser.add_argument("--suite", choices=tuple(SUITES))
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as trace:
        names = trace["names"].tolist()
        if not names or len(set(names)) != len(names) or not set(names) <= SUITES.keys():
            parser.error(f"Expected unique scenario names from {tuple(SUITES)}")
        if args.suite and args.suite not in names:
            parser.error(f"Scenario {args.suite!r} missing from {args.input}")
        args.out.mkdir(parents=True, exist_ok=True)
        for s, name in enumerate(names):
            if args.suite and args.suite != name:
                continue
            path = args.out / f"{name}.mp4"
            render(trace, s, path)
            if name == "nominal":
                mv.preview(path)
            print(path, flush=True)


if __name__ == "__main__":
    main()
