"""Synchronized MuJoCo replay of two policies controlling the same four Crazyflies."""

import argparse
import os
import subprocess
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco

SIZE = (1536, 1056)
MAP_W, MAP_H, SPAN = 720, 704, 5.96
INSET = (280, 160)
COLORS = ("#FFC74E", "#3FE4CD", "#FF86C4", "#85A9FF")
NAMES = {"nominal": "Nominal", "jitter": "Jitter", "wind": "Wind"}
PAPER, PANEL, WHITE, MUTED = "#0C131F", "#192637", "#F3F8FF", "#A9BED1"
ALARM, GOOD = "#FF825F", "#78DFAC"
BOUND, PILLAR, GAP = 2.70, 0.16, 0.12
PAIR, GOAL = 0.48, 0.25
# Draw telemetry at 2x resolution before compositing over the native camera view.
SCALE = 2 * MAP_H / SPAN


def rgba(color: str) -> str:
    """Convert an sRGB hex color into a MuJoCo material attribute."""
    return " ".join(str(c / 255) for c in ImageColor.getrgb(color)) + " 1"


def scene(boxes: np.ndarray) -> mujoco.MjModel:
    """Use the stock visual meshes, tinting the guards for agent identification."""
    xml = Path(__file__).resolve().parents[1] / "crazyflow/drones/cf21B_500.xml"
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", str(xml.parent / "assets"))
    root.append(
        ET.fromstring(
            """<visual>
            <global offwidth="720" offheight="704" fovy="42"/>
            <quality offsamples="2"/>
            <map znear="0.001" zfar="15"/>
            <headlight ambient=".58 .58 .58" diffuse=".55 .55 .55" specular=".12 .12 .12"/>
            </visual>"""
        )
    )
    world = root.find("worldbody")
    world.remove(world.find("body[@name='drone_fused']"))
    template = world.find("body")
    world.remove(template)
    ET.SubElement(template, "freejoint")
    for child in list(template):
        if child.tag in ("site", "camera") or child.get("class") == "collision":
            template.remove(child)
    for i, color in enumerate(COLORS):
        drone = deepcopy(template)
        for node in drone.iter():
            if "name" in node.attrib:
                node.set("name", f"{node.get('name')}_{i}")
            if node.get("mesh") == "prop-guards":
                del node.attrib["material"]
                node.set("rgba", rgba(color))
        world.append(drone)

    def box(x: float, y: float, z: float, dx: float, dy: float, dz: float, color: str) -> None:
        ET.SubElement(
            world,
            "geom",
            type="box",
            size=f"{dx} {dy} {dz}",
            pos=f"{x} {y} {z}",
            rgba=rgba(color),
            contype="0",
            conaffinity="0",
        )

    box(0, 0, -0.04, 9, 9, 0.04, "#111C2A")
    box(0, 0, -0.01, BOUND, BOUND, 0.011, "#1B2A3B")
    for tick in np.arange(-4, 5) * 0.6:
        box(tick, 0, 0.002, 0.005, BOUND, 0.0005, "#2B3F50")
        box(0, tick, 0.002, BOUND, 0.005, 0.0005, "#2B3F50")
    for x, y in boxes:
        box(x, y, 0.6, PILLAR, PILLAR, 0.6, "#CE5938")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def camera(
    target: np.ndarray | list[float],
    distance: float,
    azimuth: float,
    elevation: float,
    ortho: bool = False,
) -> mujoco.MjvCamera:
    """Configure the overhead or tracking camera in the recording frame."""
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
    cam.orthographic = int(ortho)
    return cam


@lru_cache(None)
def font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    """Load the two DejaVu faces shipped in the evaluation container."""
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{face}", size)


def text(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    value: str,
    size: int = 18,
    color: str = WHITE,
    bold: bool = False,
    anchor: str = "lm",
    stroke: int = 0,
) -> None:
    """Draw a label, aligned vertically about the row centre by default."""
    draw.text(
        (x, y),
        value,
        font=font(size, bold),
        fill=color,
        anchor=anchor,
        stroke_width=stroke,
        stroke_fill=PAPER,
    )


def pixels(xy: np.ndarray) -> np.ndarray:
    """Project horizontal world coordinates into the supersampled overlay."""
    return np.rint(xy * [SCALE, -SCALE] + [MAP_W, MAP_H]).astype(int)


def rect(x: int, y: int, r: int) -> tuple[int, int, int, int]:
    """Return the bounding box of a square by centre and half-width."""
    return x - r, y - r, x + r, y + r


def overlays(image: Image.Image, path: np.ndarray, goals: np.ndarray, boxes: np.ndarray) -> None:
    """Top-down projection. The path stops at the current frame, including on failed flights."""
    layer = Image.new("RGBA", (2 * MAP_W, 2 * MAP_H))
    draw = ImageDraw.Draw(layer)
    draw.rectangle(rect(MAP_W, MAP_H, round(BOUND * SCALE)), outline="#62788C", width=3)
    for x, y in pixels(boxes):
        draw.rounded_rectangle(
            rect(x, y, round((PILLAR + GAP) * SCALE)),
            radius=round(GAP * SCALE),
            outline=ALARM,
            fill=(239, 89, 42, 48),
            width=4,
        )
        d = round(PILLAR * SCALE)
        for offset in range(-d + 10, d, 19):
            length = d - abs(offset)
            draw.line(
                (
                    x + offset - length,
                    y + offset + length,
                    x + offset + length,
                    y + offset - length,
                ),
                fill="#953A23",
                width=8,
            )
    for i, (x, y) in enumerate(pixels(goals)):
        color = COLORS[i]
        r = round(GOAL * SCALE)
        for a in range(0, 360, 45):
            draw.arc(rect(x, y, r), a + 4, a + 39, fill=color, width=6)
        label_x = np.clip(x + np.sign(x - MAP_W) * (r + 35), 20, 2 * MAP_W - 20)
        text(draw, label_x, y, "ABCD"[i], 38, color, True, "mm", 4)
    tracks = pixels(path[:, :, :2]).transpose(1, 0, 2)
    if len(path) > 1:
        for color, coords in zip(COLORS, tracks, strict=True):
            points = [tuple(pt) for pt in coords]
            draw.line(points, fill=(*ImageColor.getrgb(color), 142), width=6, joint="curve")
            draw.line(points[-25:], fill=color, width=8, joint="curve")
    for i, (x, y) in enumerate(tracks[:, -1]):
        color = COLORS[i]
        # Cut a window into the telemetry so crossing trails never obscure the airframe.
        draw.ellipse(rect(x, y, 31), fill=(0, 0, 0, 0), outline=color, width=4)
        label_y = y - 57 if y > 82 else y + 57
        draw.ellipse(rect(x, label_y, 24), fill=color)
        text(draw, x, label_y, "ABCD"[i], 32, PAPER, True, "mm")
    layer = layer.resize(image.size, Image.Resampling.BOX)
    image.paste(layer, mask=layer)


def dashboard(
    image: Image.Image,
    x: int,
    method: str,
    positions: np.ndarray,
    boxes: np.ndarray,
    goals: np.ndarray,
    violation: bool,
    closeup: Image.Image,
) -> None:
    """Show instantaneous margins alongside a persistent flag for any earlier violation."""
    draw = ImageDraw.Draw(image)
    xy = positions[:, :2]
    i, j = np.triu_indices(4, 1)
    nearest = np.linalg.norm(xy[i] - xy[j], axis=-1).min()
    outside = np.maximum(np.abs(xy[:, None] - boxes) - PILLAR, 0)
    gap = np.linalg.norm(outside, axis=-1).min()
    arrived = int((np.linalg.norm(xy - goals, axis=-1) <= GOAL).sum())
    text(draw, x, 102, method, 32, bold=True)
    text(draw, x + 265, 103, f"{arrived} / 4  at goal", 22, bold=True)
    color = ALARM if violation else GOOD
    label = "Limit crossed" if violation else "Within limits"
    text(draw, x + MAP_W, 103, label, 21, color, True, "rm")
    y = 852
    image.paste(closeup, (x, y))
    draw.rounded_rectangle((x + 9, y + 9, x + 104, y + 34), radius=5, fill=PAPER)
    text(draw, x + 16, y + 22, "DRONE  A", 15, COLORS[0], True)
    left = x + INSET[0]
    draw.rectangle((left, y, x + MAP_W - 1, y + INSET[1] - 1), fill=PANEL)
    z = positions[:, 2]
    rows = (
        ("Closest pair", f"{nearest:.3f} m", f"≥ {PAIR:.2f} m", nearest >= PAIR),
        ("Pillar gap", f"{gap:.3f} m", f"≥ {GAP:.2f} m", gap >= GAP),
        ("Altitude", f"{z.min():.2f} – {z.max():.2f} m", "1 ± 0.3 m", np.all(abs(z - 1) <= 0.3)),
    )
    for k, (label, value, limit, ok) in enumerate(rows):
        row = y + 32 + k * 48
        text(draw, left + 20, row, label, 19)
        text(draw, left + 291, row, value, 20, WHITE if ok else ALARM, True, "rm")
        text(draw, x + MAP_W - 19, row, limit, 17, MUTED, anchor="rm")


def canvas(name: str, elapsed: float, duration: float) -> Image.Image:
    """Draw the shared timeline and legend for one frame."""
    image = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(image)
    text(draw, 28, 36, "Four-drone swap", 34, bold=True)
    text(draw, 392, 36, NAMES[name], 27, MUTED)
    text(draw, 1508, 36, f"{elapsed:04.2f} s  /  {duration:g} s", 25, bold=True, anchor="rm")
    draw.line((28, 68, 1508, 68), fill="#37475D", width=3)
    draw.line((28, 68, 28 + 1480 * elapsed / duration, 68), fill=GOOD, width=3)
    for a in range(0, 360, 60):
        draw.arc(rect(42, 1033, 11), a, a + 44, fill=WHITE, width=2)
    text(draw, 65, 1034, f"Goal radius {GOAL:.2f} m", color=MUTED)
    draw.rounded_rectangle(rect(295, 1033, 11), radius=4, outline=ALARM, width=2)
    draw.rectangle(rect(295, 1033, 6), fill="#CE5938")
    text(draw, 318, 1034, "Pillar + exclusion zone", color=MUTED)
    text(draw, 608, 1034, "Safety checked at 500 Hz", color=MUTED)
    text(draw, 1508, 1034, "Crazyflow   /   cf21B_500   /   MuJoCo", color=MUTED, anchor="rm")
    return image


def render(trace: np.lib.npyio.NpzFile, s: int, path: Path) -> None:
    """Replay both methods at real time and encode one H.264 video per scenario."""
    pos, quat = trace["pos"][s], trace["quat"][s]
    boxes, goals = trace["boxes"][s], trace["goals"][s]
    breached = np.logical_or.accumulate(trace["violation"][s], axis=1)
    methods, name = trace["methods"], trace["names"][s]
    dt = float(trace["dt"])
    n = pos.shape[1] - 1
    # Crazyflow stores xyzw. Each MuJoCo freejoint expects xyz followed by wxyz.
    qpos = np.concatenate((pos, quat[..., [3, 0, 1, 2]]), axis=-1)
    if qpos.shape != (2, n + 1, 4, 7) or breached.shape != (2, n + 1):
        raise ValueError("Expected two methods with four drones and aligned safety flags")
    if not np.isfinite(qpos).all() or n < 1 or n % 2 or not np.isclose(dt, 0.02):
        raise ValueError("Expected finite poses and an even number of 50 Hz steps")
    model = scene(boxes)
    data = mujoco.MjData(model)
    overhead = camera([0, 0, 1], 7, 90, -90, True)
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
            mujoco.Renderer(model, height=MAP_H, width=MAP_W) as wide,
            mujoco.Renderer(model, height=INSET[1], width=INSET[0]) as close,
        ):
            for k in range(0, n + 1, 2):
                frame = canvas(name, k * dt, n * dt)
                for m, method in enumerate(methods):
                    x = (28, 788)[m]
                    data.qpos[:] = qpos[m, k].ravel()
                    mujoco.mj_forward(model, data)
                    model.vis.global_.fovy = SPAN
                    wide.update_scene(data, camera=overhead)
                    top = Image.fromarray(wide.render())
                    overlays(top, pos[m, : k + 1], goals, boxes)
                    frame.paste(top, (x, 136))
                    model.vis.global_.fovy = 42
                    follow = camera(pos[m, k, 0], 0.29, 55, -40)
                    close.update_scene(data, camera=follow)
                    dashboard(
                        frame,
                        x,
                        method,
                        pos[m, k],
                        boxes,
                        goals,
                        breached[m, k],
                        Image.fromarray(close.render()),
                    )
                writer.send(frame.tobytes())
    finally:
        writer.close()


def preview(path: Path) -> None:
    """Generate a GIF from the nominal movie using a shared color palette."""
    filters = (
        "fps=10,scale=864:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=none"
    )
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(path),
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            filters,
            "-loop",
            "0",
            str(path.with_suffix(".gif")),
        ],
        check=True,
    )


def main() -> None:
    """Render the nominal and perturbed rollouts saved by the evaluator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/ma/traces.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/ma/movies"))
    parser.add_argument("--suite", choices=tuple(NAMES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.input, allow_pickle=False) as trace:
        for s, name in enumerate(trace["names"]):
            if name not in NAMES:
                raise ValueError(f"Unexpected scenario {name!r}")
            if args.suite and name != args.suite:
                continue
            path = args.out / f"{name}.mp4"
            render(trace, s, path)
            if name == "nominal":
                preview(path)
            print(path, flush=True)


if __name__ == "__main__":
    main()
