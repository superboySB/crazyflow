"""Render measured qpos with the upstream MJCF, a moving target and flight instruments."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from . import source
from .evaluate import ALL, scene

BG = "#0b1725"
PANEL = "#112439"
DIM = "#a1b7ca"
WHITE = "#f3f5fa"
MINT = "#52e8c1"
RED = "#ff816d"
GOLD = "#ffc767"
BLUE = "#8acbff"
GRID = "#23415a"
COLORS = [RED, BLUE, GOLD]
LABELS = {
    "recovery-no-payload": "Unladen recovery",
    "recovery": "Return to the setpoint",
    "recovery-heavy": "Heavy payload",
    "figure_eight": "Figure-eight tracking",
    "recovery-noisy": "Noisy observations",
}


@lru_cache(None)
def font(size, bold):
    base = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
    return ImageFont.truetype(base + ("-Bold" if bold else "") + ".ttf", size)


def label(draw, pos, text, color=WHITE, size=20, bold=False, anchor="la"):
    draw.text(pos, str(text), font=font(size, bold), fill=color, anchor=anchor)


def line(d, xy, color, width=2):
    if len(xy) > 1:
        d.line(list(map(tuple, xy)), fill=color, width=width, joint="curve")


def dot(d, xy, r, color):
    x, y = xy
    d.ellipse((x - r, y - r, x + r, y + r), fill=color)


class Replay:
    def __init__(self, case, tag, index, root):
        self.case = case
        self.tag = tag
        self.index = index
        meta = json.loads((root / "scores.json").read_text())
        self.n = meta["quads"]
        with np.load(root / case / (tag + ".npz"), allow_pickle=False) as a:
            end = a["failure"][:, index]
            self.failed = bool(end.any())
            count = int(np.flatnonzero(end)[0] + 1) if self.failed else len(end)
            self.poses = a["qpos"][:count, index].copy()
            self.payload = a["payload"][:count, index].copy()
            self.goals = a["goal"][:count, index].copy()
            self.motors = a["act"][:count, index].copy()
        self.err = np.linalg.norm(self.payload - self.goals, axis=-1)
        cfg = scene(case, self.n, len(end))
        self.free = case == "recovery-no-payload"
        self.mass = cfg["payload_mass"]
        self.length = cfg["cable_length"]
        from crazymarl.builders.quad_env_builder import QuadEnvGenerator

        generator = QuadEnvGenerator(
            self.n, cable_length=self.length, payload_mass=self.mass, payload=not self.free
        )
        self.model = mujoco.MjModel.from_xml_string(generator.generate_xml())
        self.data = mujoco.MjData(self.model)
        self.model.vis.quality.offsamples = 2
        self.model.site("goal_marker").size[0] = 0.016
        self.model.site("goal_marker").rgba[:] = (0.2, 1.0, 0.75, 0.95)
        self.renderer = mujoco.Renderer(self.model, width=976, height=624)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.elevation = -17.0
        self.camera.distance = 1.22 if self.length > 0.4 else 1.04
        self.coord = self.poses.reshape(count, -1, 7)[:, :, 0:3]
        if self.free:
            self.coord = np.repeat(self.coord, 2, axis=1)
            self.camera.distance = 0.68
        if self.n > 1:
            vec = self.coord[:, 1] - self.coord[:, 2]
            angle = np.unwrap(np.arctan2(vec[:, 1], vec[:, 0]))
            init = np.degrees(angle[0]) + 90
            self.angle = init + np.degrees(np.clip(angle - angle[0], -1.0, 1.0)) * 0.65
        else:
            self.angle = np.full(count, -125.0)
        self.center = np.mean(self.coord[:, 1:], axis=1) * 0.47 + self.coord[:, 0, :] * 0.53
        self.extent = max(1.18, float(np.abs(self.coord[:, :, :2]).max()) + 0.1)
        self.limit = max(0.35, float(np.nanmax(self.err)) * 1.1)
        self.clock = len(end) / 250.0
        self.trail = np.asarray([self.xy(p) for p in self.payload])
        self.target = np.asarray([self.xy(p) for p in self.goals])

    def xy(self, p):
        return (1216 + 139 * p[0] / self.extent, 351 - 139 * p[1] / self.extent)

    def view(self, i):
        self.model.site("goal_marker").pos[:] = self.goals[i]
        self.data.qpos[:] = self.poses[i]
        mujoco.mj_forward(self.model, self.data)
        self.camera.lookat[:] = self.center[i]
        self.camera.azimuth = float(self.angle[i])
        self.renderer.update_scene(self.data, camera=self.camera)
        return Image.fromarray(self.renderer.render())

    def render(self, i):
        image = Image.new("RGB", (1440, 900), BG)
        image.paste(self.view(i), (24, 112))
        d = ImageDraw.Draw(image)
        label(
            d,
            (27, 18),
            f"CRAZYMARL    /    {self.n} AIRCRAFT     •     "
            f"{self.tag.upper()}    /    RUN {self.index + 1:02}",
            MINT,
            17,
            True,
        )
        label(d, (24, 47), LABELS[self.case], WHITE, 36, True)
        label(d, (1416, 22), "MJX    •    250 Hz", DIM, 17, True, "ra")
        label(d, (1416, 50), f"{i / 250:05.2f}  /  {self.clock:.1f} s", WHITE, 30, True, "ra")
        d.rounded_rectangle((1018, 112, 1416, 738), 18, PANEL)
        label(d, (1042, 132), "TOP VIEW    /    XY", WHITE, 19, True)
        label(d, (1392, 134), f"±{self.extent:.1f} m", DIM, 16, False, "ra")
        for j in range(5):
            z = 139 - 69.5 * j
            d.line((1077, 351 + z, 1355, 351 + z), GRID, 2)
            d.line((1216 + z, 212, 1216 + z, 490), GRID, 2)
        if self.case == "figure_eight":
            line(d, self.target[::15], "#306e6e", 3)
        line(d, self.trail[: i + 1 : 3], WHITE, 3)
        for a in range(self.n):
            q = self.xy(self.coord[i, a + 1])
            d.line((self.xy(self.payload[i]), q), DIM, 1)
            dot(d, q, 5, COLORS[a])
        dot(d, self.target[i], 9, MINT)
        dot(d, self.trail[i], 6, WHITE)
        dot(d, (1049, 531), 6, WHITE)
        label(d, (1065, 518), "aircraft" if self.free else "payload", WHITE, 18)
        dot(d, (1189, 531), 6, MINT)
        label(d, (1205, 518), "target", MINT, 18)
        d.line((1042, 564, 1392, 564), GRID, 2)
        label(d, (1042, 581), "LIFT COMMANDS", DIM, 16, True)
        for a, v in enumerate((self.motors[i].mean(-1) + 1) * 0.5):
            y = 618 + a * 34
            label(d, (1043, y), f"Q{a + 1}", COLORS[a], 17, True)
            d.rounded_rectangle((1090, y + 6, 1322, y + 15), 5, GRID)
            d.rounded_rectangle((1090, y + 6, 1090 + max(1, v * 232), y + 15), 5, COLORS[a])
            label(d, (1392, y - 1), f"{v * 100:.0f}%", WHITE, 17, False, "ra")
        d.rounded_rectangle((46, 134, 355, 173), 13, BG)
        rig = f"LOAD {self.mass * 1e3:g} g   /   CABLE {self.length * 100:.0f} cm"
        label(d, (60, 141), "NO PAYLOAD" if self.free else rig, WHITE, 17, True)
        d.rounded_rectangle((24, 756, 1416, 882), 16, PANEL)
        label(d, (47, 772), "POSITION ERROR" if self.free else "PAYLOAD ERROR", DIM, 17, True)
        label(d, (45, 808), f"{self.err[i] * 100:.1f} cm", WHITE, 34, True)
        for z in (0, 0.5, 1):
            y = 858 - z * 78
            d.line((325, y, 1384, y), GRID, 1)
            label(d, (312, y), f"{z * self.limit:.2f} m", DIM, 13, False, "rm")
        ix = np.r_[np.arange(0, i, 5), i]
        points = np.stack(
            (325 + 1059 * ix / (250 * self.clock), 858 - self.err[ix] / self.limit * 78), -1
        )
        line(d, points, MINT, 3)
        dot(d, points[-1], 5, MINT)
        if self.failed and i == len(self.err) - 1:
            d.rounded_rectangle((44, 660, 377, 715), 12, BG)
            label(d, (65, 671), "EPISODE TERMINATED", RED, 22, True)
        return image


def record(case, args):
    root = source.resolve(args.scores)
    out = source.resolve(args.out)
    out.mkdir(exist_ok=True, parents=True)
    index = args.index
    if args.select:
        meta = json.loads((root / "scores.json").read_text())
        with np.load(root / "outcomes.npz") as data:
            key = "survived" if args.select == "stop" else "success"
            mask = data[f"{case}__{args.run}__{key}"][: meta["keep"]]
            chosen = np.flatnonzero(mask if args.select == "success" else ~mask)
        if len(chosen) == 0:
            print("No matching saved trace:", case, args.run, args.select)
            return
        index = int(chosen[0])
    replay = Replay(case, args.run, index, root)
    file = out / f"{args.run}-{case}-{index}.mp4"
    writer = imageio_ffmpeg.write_frames(
        str(file),
        (1440, 900),
        fps=25,
        codec="libx264",
        output_params=["-crf", "18", "-threads", "3", "-movflags", "+faststart"],
        macro_block_size=1,
    )
    writer.send(None)
    preview = []
    try:
        for k, i in enumerate(range(0, len(replay.err), 10)):
            if args.max_frames and k >= args.max_frames:
                break
            image = replay.render(
                min(i + 9, len(replay.err) - 1) if k and i + 10 >= len(replay.err) else i
            )
            if not k:
                image.save(file.with_suffix(".png"))
            writer.send(np.asarray(image))
            if args.gif and k % 5 == 0:
                small = image.resize((640, 400), Image.Resampling.LANCZOS)
                if not preview:
                    # The checkerboard dominates an adaptive palette. Reserve the instrument colors.
                    palette = Image.new("P", (1, 1))
                    brand = [MINT, RED, BLUE, GOLD, WHITE, DIM, BG, PANEL, GRID, "#306e6e"]
                    swatches = [v for code in brand for v in ImageColor.getrgb(code)]
                    sampled = small.quantize(colors=96, dither=Image.Dither.NONE).getpalette()
                    palette.putpalette((swatches + sampled + [0] * 768)[:768])
                frame = small.quantize(palette=palette, dither=Image.Dither.NONE)
                preview.append(frame)
        if replay.failed:
            for _ in range(18):
                writer.send(np.asarray(image))
    finally:
        writer.close()
        replay.renderer.close()
    if preview:
        preview[0].save(
            file.with_suffix(".gif"), save_all=True, append_images=preview[1:], loop=0, duration=80
        )
    print(file)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scores", type=Path, default=Path("outputs/test"))
    p.add_argument("--out", type=Path, default=Path("outputs/movies"))
    p.add_argument("--suites", choices=ALL, nargs="+", default=["figure_eight"])
    p.add_argument("--run", default="residual_11")
    choose = p.add_mutually_exclusive_group()
    choose.add_argument("--index", type=int, default=0)
    choose.add_argument("--select", choices=["success", "miss", "stop"])
    p.add_argument("--max-frames", type=int)
    p.add_argument("--gif", action="store_true")
    args = p.parse_args()
    source.start()
    for case in args.suites:
        record(case, args)


if __name__ == "__main__":
    main()
