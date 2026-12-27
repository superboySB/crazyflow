"""Record the pinned Genesis camera and live metrics from one complete flight."""

import math
import subprocess
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from . import challenge, core

WIDTH, HEIGHT = 1360, 768
FPS = 25
LABELS = {
    "normal": "Nominal",
    "gust": "Alternating gust",
    "lag": "10 ms delay",
    "combined": "Gust + 10 ms delay",
}
BG, PANEL, GRID = "#071829", "#0f253b", "#243e54"
FG, MUTED, AQUA, AMBER, PINK = "#f0f5fa", "#97b3c8", "#56e4d3", "#ffc475", "#ff81b5"


def camera_scene(device):
    import genesis as gs

    # Keep FLARE's sphere, drone, tether and plane. Only change the camera and reference frame.
    gs.options.VisOptions.model_fields["show_world_frame"].default = False
    gs.options.VisOptions.model_rebuild(force=True)
    original = gs.Scene.add_camera

    def compact(self, *args, **kwargs):
        kwargs.update(res=(1024, 576), GUI=False)
        return original(self, *args, **kwargs)

    gs.Scene.add_camera = compact
    try:
        return core.scene(1, device, camera=True)
    finally:
        gs.Scene.add_camera = original


@lru_cache
def font(size, bold):
    from matplotlib import font_manager

    path = font_manager.findfont(
        font_manager.FontProperties(
            family="DejaVu Sans", weight="bold" if bold else "normal"
        )
    )
    return ImageFont.truetype(path, size)


def canvas(pixels, name, scene, route, log):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    image.paste(Image.fromarray(pixels), (16, 74))
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size=18, color=FG, bold=False, anchor="lm"):
        draw.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)

    def dot(x, y, r, color):
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)

    t = len(log)
    recent = log[-1]
    label(20, 34, "FLARE", 30, AQUA, True)
    label(157, 35, "AGILE WAYPOINT PASSING", 19, FG, True)
    label(497, 35, name, 19, MUTED)
    label(1036, 35, LABELS[scene], 21, AMBER, True, "rm")
    label(1060, 36, f"ROUTE  {route:02d}", 16, MUTED, True)
    label(1340, 36, f"{t / 100:05.2f} s", 22, FG, True, "rm")
    draw.rectangle((1056, 74, 1344, 650), fill=PANEL)
    label(1072, 96, "TOP VIEW", 15, MUTED, True)
    label(1326, 96, "4 m", 15, MUTED, False, "rm")
    center = (1200, 244)

    def project(p):
        XY = np.clip(np.array(p[:2]) * (63, -63), -126, 126) + center
        return tuple(XY.tolist())

    for k in range(-2, 3):
        x, y = project((k, k))
        draw.line((x, 118, x, 370), fill=GRID)
        draw.line((1074, y, 1326, y), fill=GRID)
    for col, key in ((PINK, "load"), (AQUA, "xyz")):
        draw.line(
            [project(row[key]) for row in log[-280::2]] + [project(recent[key])],
            fill=col,
            width=2,
        )
        dot(*project(recent[key]), 5, col)
    wx, wy = project(recent["goal"])
    draw.ellipse((wx - 31, wy - 31, wx + 31, wy + 31), outline=AMBER, width=2)
    dot(wx, wy, 4, AMBER)
    for x, text, col in (
        (1074, "UAV", AQUA),
        (1150, "Load", PINK),
        (1232, "Goal", AMBER),
    ):
        dot(x + 3, 390, 4, col)
        label(x + 15, 390, text, 15)
    draw.line((1074, 416, 1326, 416), fill=GRID)
    for i, (text, val, unit, col) in enumerate(
        (
            ("Passed", str(recent["passes"]), "", AQUA),
            ("Distance", f"{recent['distance']:.2f}", " m", FG),
            ("Speed", f"{recent['speed']:.2f}", " m/s", FG),
            (
                "Cable angle",
                f"{recent['angle']:.1f}",
                "°",
                AMBER if recent["angle"] > 75 else FG,
            ),
            ("Unsafe steps", str(recent["unsafe"]), "", FG),
        )
    ):
        y = 445 + 42 * i
        label(1074, y, text, 16, MUTED)
        label(1326, y, val + unit, 23, col, True, "rm")
    label(20, 685, "Cable angle", 18, FG, True)
    label(20, 717, "Body frame", 16, MUTED)
    chart = (184, 669, 1298, 748)
    x0, y0, x1, y1 = chart

    def point(step, angle):
        return (x0 + step * (x1 - x0) / 1500, y1 - min(angle, 90) * (y1 - y0) / 90)

    draw.rectangle(chart, fill=PANEL)
    for tick in range(0, 1501, 100):
        x, _ = point(tick, 0)
        draw.line((x, y0, x, y1), fill=GRID)
    _, y = point(0, 75)
    draw.line((x0, y, x1, y), fill=AMBER)
    label(1309, y, "75°", 15, AMBER)
    label(1309, y1 - 4, "0°", 15, MUTED)
    draw.line(
        [point(k, row["angle"]) for k, row in enumerate(log, 1)], width=2, fill=AQUA
    )
    dot(*point(t, recent["angle"]), 4, AQUA)
    return image


@torch.no_grad()
def record(args):
    device = core.boot(challenge.FILM)
    policy = (
        core.OFFICIAL
        if args.name == "upstream"
        else args.source / args.name / "best.pt"
    )
    weights = core.actor(policy, device)
    env = camera_scene(device)
    route = challenge.routes(challenge.FILM, args.route + 1)[-1:]
    episode = challenge.Challenge(env, route, [args.scene])
    sensor = episode.monitor
    obs = episode.reset()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.name}-{args.scene}-{args.route}"
    writer = imageio_ffmpeg.write_frames(
        str(out / (stem + ".mp4")),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        quality=None,
        output_params=[
            "-crf",
            "18",
            "-preset",
            "fast",
            "-threads",
            "3",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    log = []
    passes = unsafe = rendered = 0
    look = None
    try:
        for t in range(1, args.frames + 1):
            obs, _, _, done, _ = episode.step(core.actions(weights, obs))
            # FLARE's step resets terminated environments immediately. Do not render the reset.
            if done.item():
                break
            angle = math.degrees(sensor.angle.item())
            unsafe += int(angle > 75)
            passes += int(sensor.arrivals.item())
            row = dict(
                xyz=sensor.pos[0].tolist(),
                load=sensor.payload[0].tolist(),
                goal=sensor.waypoint[0].tolist(),
                passes=passes,
                unsafe=unsafe,
                distance=sensor.error.item(),
                angle=angle,
                speed=float(torch.linalg.vector_norm(sensor.vel)),
            )
            log.append(row)
            if t % (100 // FPS):
                continue
            xyz = np.array(row["xyz"])
            center = 0.68 * xyz + 0.32 * np.array(row["load"])
            aim = center + 0.12 * np.clip(np.array(row["goal"]) - xyz, -0.9, 0.9)
            look = aim if look is None else 0.45 * look + 0.55 * aim
            env.cam.set_pose(pos=look + np.array([1.48, -1.97, 0.72]), lookat=look)
            pixels = env.cam.render()[0]
            frame = canvas(pixels, args.name, args.scene, args.route, log)
            writer.send(frame.tobytes())
            if t == min(args.frames, 200):
                frame.save(out / (stem + ".png"))
            rendered += 1
    finally:
        writer.close()
    if not rendered:
        raise RuntimeError("No frames to encode")
    stats = dict(
        name=args.name,
        sha256=core.digest(policy),
        scene=args.scene,
        key=challenge.FILM,
        route=args.route,
        device=device,
        steps=len(log),
        completed=len(log) == args.frames,
        passes=passes,
        unsafe=unsafe,
        peak_deg=max(row["angle"] for row in log),
        speed=float(np.mean([row["speed"] for row in log])),
        frames=rendered,
        fps=FPS,
    )
    core.write(out / (stem + ".json"), stats)
    np.savez_compressed(
        out / (stem + ".npz"),
        **{k: np.asarray([r[k] for r in log], dtype=np.float32) for k in log[0]},
    )
    if args.preview:
        preview(out / stem)
    print(stats, flush=True)


def preview(stem):
    """Create a five-second palette-optimized README preview from the encoded RGB frames."""
    graph = (
        "fps=10,scale=748:-2:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    )
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-t",
            "5",
            "-i",
            str(stem) + ".mp4",
            "-filter_complex",
            graph,
            str(stem) + ".gif",
        ],
        check=True,
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="upstream")
    parser.add_argument("--scene", default="normal", choices=tuple(LABELS))
    parser.add_argument("--route", type=int, default=0)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/films"))
    parser.add_argument("--frames", type=int, default=1500)
    parser.add_argument(
        "--preview", action="store_true", help="Write a short GIF beside the MP4"
    )
    args = parser.parse_args()
    if not 0 <= args.route < 256 or not 4 <= args.frames <= 1500:
        parser.error("Use route 0 to 255, frames 4 to 1500")
    record(args)


if __name__ == "__main__":
    main()
