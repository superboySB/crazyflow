"""Synchronized, telemetry-backed replay of the first blocked route in every family."""

import argparse
import csv
import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .viewer import label, pairs

SIZE = (1600, 900)
HZ, FPS = 150, 20
SWITCH = 8 * HZ
PANEL, BG, INK, MUTED = "#11222e", "#07121c", "#f0f7fb", "#a2b8c7"
TEAL, GOLD, BLUE, PINK = "#5af4cb", "#ffca5a", "#79baff", "#eaa4ff"
RESULT = {
    "success": ("ARRIVED", TEAL),
    "collision": ("COLLISION", "#ff8878"),
    "timeout": ("TIMEOUT", GOLD),
}
POLICIES = {
    "robust": ("RGB YOPO", TEAL),
    "ppo": ("CrazyRL ToF", GOLD),
    "scale": ("ScaleNav ToF", BLUE),
    "yopo5": ("Depth YOPO 5m", PINK),
}
MATTE = {
    "material_matte": ("RGB · materials", TEAL),
    "robust_matte": ("RGB · shadows", BLUE),
    "ppo": POLICIES["ppo"],
    "yopo5": POLICIES["yopo5"],
}
MAP = (1024, 554)
CAMERA = (1088, 138, 480, 288)
CORNERS = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])


@dataclass
class Track:
    name: str
    color: str
    result: str
    pos: np.ndarray
    path: np.ndarray
    gap: np.ndarray
    efficiency: float

    @property
    def end(self):
        return len(self.pos) - 1


def track(row, ticks, start, boxes, radius, style):
    """Verify the trajectory, then compute running numbers at the recorded physical rate."""
    state = ticks[:, :17].astype("<f4")
    if len(state) != int(row["ticks"]) or sha256(state.tobytes()).hexdigest() != row["trace"]:
        raise ValueError("Mismatched flight trace")
    pos = np.vstack((start, state[:, :3])).astype(float)
    path = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pos, axis=0), axis=-1))]
    d = np.abs(pos[:, None] - boxes[:, :3]) - boxes[:, 3:6]
    distances = np.linalg.norm(d.clip(0), axis=-1) + d.max(-1).clip(max=0)
    gaps = distances.min(-1) - radius
    # The shared scorer starts at tick 1, while the drawing also includes the start pose.
    gaps[1:] = np.minimum.accumulate(gaps[1:])
    if not np.allclose(
        [path[-1], gaps[-1]], [float(row["length_m"]), float(row["clearance_m"])], atol=1e-5
    ):
        raise ValueError("Mismatched path or clearance")
    return Track(*style, row["result"], pos, path, gaps, float(row["efficiency"]))


def chapters(root, matte=False):
    policies = MATTE if matte else POLICIES
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["ticks_hz"] != HZ:
        raise ValueError("Expected 150 Hz physics")
    rows = {}
    for name in policies:
        with (root / name / "episodes.csv").open() as stream:
            for row in csv.DictReader(stream):
                seed = int(row["seed"])
                if seed % 1000 == 1:
                    if row["policy"] != name or row["blocked"] != "1":
                        raise ValueError("Expected the first blocked route")
                    rows.setdefault(seed, []).append(row)
    for index, (seed, group) in enumerate(sorted(rows.items()), 1):
        if [r["policy"] for r in group] != list(policies) or len({r["layout"] for r in group}) != 1:
            raise ValueError("Missing or unpaired policy recordings")
        family = group[0]["family"]
        tracks = []
        for row in group:
            with np.load(root / row["policy"] / f"{family}-{seed}.npz", allow_pickle=False) as data:
                start = data["start"] if "start" in data else data["state"][0, :3]
                boxes, goal = data["boxes"], data["goal"]
                layout = np.concatenate((start, goal, boxes.ravel())).astype("<f4")
                if sha256(layout.tobytes()).hexdigest() != row["layout"]:
                    raise ValueError("Mismatched geometry")
                tracks.append(
                    track(
                        row,
                        data["ticks"],
                        start,
                        boxes,
                        protocol["radius"],
                        policies[row["policy"]],
                    )
                )
                if len(tracks) == 1:
                    frames = data["rgb"]
                    times = np.rint(data["time"] * HZ).astype(int)
                    if (
                        times[0] != 0
                        or times[-1] != tracks[0].end
                        or len(frames) != len(times)
                        or np.any(np.diff(times) <= 0)
                        or not np.allclose(data["state"][:, :3], tracks[0].pos[times], atol=1e-5)
                    ):
                        raise ValueError("Camera clock disagrees with flight")
        yield Chapter(
            index,
            len(rows),
            family,
            seed,
            tracks,
            boxes,
            goal,
            protocol["tolerance"],
            times,
            frames,
        )


def timeline(end):
    """One physical clock, at 2x then 8x. Always show the exact final tick."""
    ticks = range(0, min(end, SWITCH), HZ * 2 // FPS)
    return [*ticks, *range(SWITCH, end, HZ * 8 // FPS), end]


class Projection:
    """Orthographic cutaway. The longer direction from start to goal runs left to right."""

    def __init__(self, boxes, tracks, goal, tolerance):
        self.image = Image.new("RGB", MAP, PANEL)
        d = ImageDraw.Draw(self.image, "RGBA")
        start = tracks[0].pos[0]
        forward = np.zeros(3)
        axis = np.argmax(abs(goal[:2] - start[:2]))
        forward[axis] = np.sign(goal[axis] - start[axis])
        up = np.array([0, 0, 1])
        side = np.cross(up, forward)
        az, el = -0.20, 1.10
        right = np.cos(az) * forward + np.sin(az) * side
        away = np.cross(up, right)
        eye = -np.cos(el) * away + np.sin(el) * up
        self.basis = np.stack([right, -np.sin(el) * away - np.cos(el) * up], axis=1)
        ground = boxes[0]
        # The ceiling would cover the entire scene. Cut away the two front walls too.
        blocks = []
        for b in boxes[1:]:
            if np.allclose(b[3:5], ground[3:5]):
                continue
            delta = b[:2] - ground[:2]
            if (abs(delta) > ground[3:5]).any() and delta @ eye[:2] > 0:
                continue
            blocks.append(b)
        floor = ground[:3] + CORNERS[[1, 3, 7, 5]] * ground[3:6]
        # Crop outer walls when necessary, always showing the full flight paths.
        focus = np.vstack([*[t.pos for t in tracks], goal + tolerance * CORNERS]) @ self.basis
        lo, hi = focus.min(0), focus.max(0)
        self.scale = min(126, 792 / (hi[0] - lo[0]), 391 / (hi[1] - lo[1]))
        self.offset = np.array(MAP) / 2 - self.scale * (lo + hi) / 2 + [0, 20]
        fp = pairs(self.project(floor))
        d.polygon([(x, y + 9) for x, y in fp], "#081724")
        d.polygon(fp, "#203a47", "#617986", 2)
        # World-fixed 1 m floor grid.
        for a in (0, 1):
            begin, end = floor.min(0), floor.max(0)
            for v in np.arange(np.ceil(begin[a]), end[a]):
                line = np.stack([begin, end])
                line[:, a] = v
                d.line(pairs(self.project(line)), "#a6d5dd33", 1)
        for b in blocks:
            corners = b[:3] + CORNERS[[0, 2, 6, 4]] * b[3:6]
            corners[:, 2] = 0
            d.polygon(pairs(self.project(corners)), "#04121ca8")
        for b in sorted(blocks, key=lambda b: b[:3] @ eye):
            pts = self.project(b[:3] + CORNERS * b[3:6])
            base = b[6:] * 157 + [41, 60, 76]
            outer = np.any(abs(b[:2] - ground[:2]) > ground[3:5])
            for a, v in enumerate((0.68, 0.85, 1.12)):
                face = pts[CORNERS[:, a] == np.sign(eye[a])][[0, 1, 3, 2]]
                fill = (*np.clip(base * v, 0, 255).astype(int), 76 if outer else 205)
                d.polygon(pairs(face), fill, "#d7faff39" if outer else "#e8fafe78", 1)
        # The orthographic silhouette of the 3D arrival sphere is a circle.
        s, g = self.project([start, goal])
        for u in np.arange(0, 1, 0.05):
            d.line(pairs([s + u * (g - s), s + (u + 0.024) * (g - s)]), "#ecfcff72", 2)
        d.circle(tuple(g), self.scale * tolerance, "#c7fae629", "#d5f7e6", 2)
        for pt, text, offset in ((s, "START", -61), (g, "GOAL", 61 + self.scale * tolerance)):
            d.circle(tuple(pt), 6, "#11273a", INK, 2)
            x, y = pt + [offset, 0]
            d.rounded_rectangle((x - 40, y - 14, x + 40, y + 14), 6, "#071623d9")
            label(d, x, y, text, 16, INK, bold=True, anchor="mm")
        d.rectangle((0, 0, MAP[0], 48), PANEL)
        label(d, 20, 25, "FLIGHT PATHS", 20, INK, bold=True)
        label(d, 200, 25, f"GOAL RADIUS  {tolerance:.2f} m", 17, MUTED)
        label(d, MAP[0] - 20, 25, "1 m GRID   /   CUTAWAY", 17, MUTED, anchor="rm")
        self.paths = [self.project(t.pos) for t in tracks]

    def project(self, points):
        return np.asarray(points) @ self.basis * self.scale + self.offset

    def render(self, tracks, tick):
        image = self.image.copy()
        d = ImageDraw.Draw(image, "RGBA")
        series = list(zip(self.paths, tracks))
        for pts, t in reversed(series):
            k = min(t.end, tick)
            if k:
                line = pairs(pts[:k:3]) + [tuple(pts[k])]
                width = 6 if t.color == TEAL else 4
                d.line(line, "#07151dbc", width + 4)
                d.line(line, t.color, width)
        for pts, t in reversed(series):
            k = min(t.end, tick)
            x, y = pts[k]
            if k == t.end:
                d.circle((x, y), 13, BG, t.color, 3)
                if t.result == "collision":
                    for i in [-1, 1]:
                        d.line((x - 5, y + i * 5, x + 5, y - i * 5), RESULT[t.result][1], 3)
                elif t.result == "success":
                    d.line((x - 6, y, x - 2, y + 5, x + 6, y - 5), t.color, 3)
                else:
                    d.line((x, y - 7, x, y, x + 5, y + 3), GOLD, 3)
            else:
                z = t.pos[k, 2]
                d.line((x, y, x, y - z * self.basis[2, 1] * self.scale), t.color + "80", 2)
                d.circle((x, y), 12 if t.color == TEAL else 10, BG, t.color, 3)
                d.circle((x, y), 6 if t.color == TEAL else 4, t.color)
        return image


class Chapter:
    def __init__(self, index, total, family, seed, tracks, boxes, goal, tolerance, times, frames):
        self.tracks, self.goal, self.tolerance = tracks, goal, tolerance
        self.times, self.frames = times, frames
        self.end = max(t.end for t in tracks)
        self.scene = Projection(boxes, tracks, goal, tolerance)
        self.base = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(self.base)
        label(d, 32, 52, "Crazyflow", 32, TEAL, bold=True)
        d.line((238, 31, 238, 74), "#435965", 2)
        label(d, 264, 52, f"{index:02d} / {total:02d}", 24, MUTED, bold=True)
        label(d, 398, 51, family.title(), 40, INK, bold=True)
        label(d, 1056, 52, f"BLOCKED ROUTE    #{seed}", 21, MUTED, anchor="rm")
        label(d, 1088, 114, "ONBOARD RGB", 20, TEAL, bold=True)
        self.columns = [1178, 1302, 1434, 1554]
        for x, key in zip(self.columns, ["Time", "Path", "Min gap", "Efficiency"]):
            label(d, x, 461, key, 19, MUTED, anchor="rm")
        for i, t in enumerate(tracks):
            y = 483 + i * 99
            d.rounded_rectangle((1088, y, 1568, y + 90), 9, "#133339" if not i else PANEL)
            d.rounded_rectangle((1088, y, 1095, y + 90), 3, t.color)
            label(d, 1111, y + 25, t.name, 25, t.color, bold=True)
        d.rectangle((32, 675, 1056, 870), PANEL)
        label(d, 52, 700, "ALTITUDE", 20, INK, bold=True)
        label(d, 1034, 700, f"GOAL HEIGHT  {goal[2]:.2f} m", 17, MUTED, anchor="rm")
        self.top = max(2, int(np.ceil(max(t.pos[:, 2].max() for t in tracks))))
        self.width = 923
        for z in range(0, self.top + 1, int(np.ceil(self.top / 4))):
            y = self.altitude(z)
            d.line((99, y, 1022, y), "#34515f")
            label(d, 85, y, f"{z} m", 16, MUTED, anchor="rm")
        y = self.altitude(goal[2])
        for x in range(99, 1014, 16):
            d.line((x, y, x + 7, y), "#91aeba", 2)
        for x in np.linspace(0, self.width, 5):
            label(d, 99 + x, 849, f"{x / self.width * self.end / HZ:.1f} s", 17, MUTED, anchor="mm")
        self.series = [
            np.column_stack(
                (99 + np.arange(t.end + 1) / self.end * self.width, self.altitude(t.pos[:, 2]))
            )
            for t in tracks
        ]

    def altitude(self, z):
        return 822 - z / self.top * 90

    def frame(self, tick):
        screen = self.base.copy()
        d = ImageDraw.Draw(screen)
        screen.paste(self.scene.render(self.tracks, tick), (32, 98))
        label(d, 1088, 52, f"{tick / HZ:05.2f} s", 34, INK, bold=True)
        play = "RESULT" if tick == self.end else "PLAY   2×" if tick < SWITCH else "PLAY   8×"
        d.rounded_rectangle((1390, 32, 1568, 74), 20, "#1b3342")
        label(d, 1479, 52, play, 21, INK, anchor="mm", bold=True)
        # Hold the most recent recorded RGB image between decisions, also after termination.
        k = np.searchsorted(self.times, tick, side="right") - 1
        x, y, w, h = CAMERA
        camera = Image.fromarray(self.frames[k]).resize((w, h), Image.Resampling.NEAREST)
        screen.paste(camera, (x, y))
        caption = (
            f"HELD AT  {self.tracks[0].end / HZ:.2f} s"
            if tick >= self.tracks[0].end
            else "80 × 48   /   10 Hz"
        )
        label(d, 1568, 114, caption, 19, MUTED, anchor="rm")
        for i, (t, series) in enumerate(zip(self.tracks, self.series)):
            k = min(tick, t.end)
            y = 483 + i * 99
            done = tick >= t.end
            status, color = RESULT[t.result] if done else ("FLYING", MUTED)
            label(d, 1554, y + 25, status, 19, color, bold=True, anchor="rm")
            stats = (
                f"{k / HZ:.2f} s",
                f"{t.path[k]:.2f} m",
                f"{t.gap[k] * 100:.1f} cm" if t.gap[k] > 0 else "0 cm",
                f"{t.efficiency:.1%}" if done else "–",
            )
            for x, value in zip(self.columns, stats):
                label(d, x, y + 63, value, 20, INK, anchor="rm")
            progress = np.clip(
                (np.linalg.norm(self.goal - t.pos[0]) - np.linalg.norm(self.goal - t.pos[k]))
                / (np.linalg.norm(self.goal - t.pos[0]) - self.tolerance),
                0,
                1,
            )
            if progress:
                d.line((1098, y + 88, 1098 + 462 * progress, y + 88), t.color, 3)
            if k:
                d.line(pairs(series[:k:4]) + [tuple(series[k])], t.color, 4 if i == 0 else 3)
            d.circle(tuple(series[k]), 5, t.color, BG, 1)
        x = 99 + tick / self.end * self.width
        d.line((x, 724, x, 825), INK, 1)
        return screen


def movie(root, mp4=None, gif=None, matte=False):
    if not mp4 and not gif:
        raise ValueError("Choose --mp4 or --gif")
    for path, ext in ((mp4, ".mp4"), (gif, ".gif")):
        if path:
            if path.suffix.lower() != ext:
                raise ValueError(f"Expected {ext}")
            path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    previews, durations = [], []
    total = 0
    try:
        for shot in chapters(root, matte=matte):
            total += 1
            if mp4:
                if writer is None:
                    import imageio_ffmpeg

                    writer = imageio_ffmpeg.write_frames(
                        str(mp4),
                        SIZE,
                        fps=FPS,
                        codec="libx264",
                        quality=None,
                        macro_block_size=2,
                        output_params=[
                            "-crf",
                            "22",
                            "-preset",
                            "veryfast",
                            "-movflags",
                            "+faststart",
                        ],
                    )
                    writer.send(None)
                for tick in timeline(shot.end):
                    frame = shot.frame(tick).tobytes()
                    writer.send(frame)
                for _ in range(FPS - 1):
                    writer.send(frame)
            if gif:
                rgb = shot.tracks[0]
                stop = min(rgb.end, SWITCH)
                event = int(rgb.gap[1 : stop + 1].argmin()) + 1
                start = int(np.clip(event - HZ, 0, max(0, stop - 2 * HZ)))
                ticks = [*range(start, min(stop, start + 2 * HZ), HZ // 5), shot.end]
                samples = [
                    shot.frame(i).resize((800, 450), Image.Resampling.LANCZOS) for i in ticks
                ]
                # Preserve the thin, saturated policy lines in the reduced GIF palette.
                strip = Image.new("RGB", (240, 135 * len(samples) + 12))
                for i, im in enumerate(samples):
                    strip.paste(im.resize((240, 135)), (0, 135 * i))
                for i, t in enumerate(shot.tracks):
                    strip.paste(t.color, (60 * i, strip.height - 12, 60 * (i + 1), strip.height))
                palette = strip.quantize(colors=256)
                previews.extend(
                    im.quantize(palette=palette, dither=Image.Dither.NONE) for im in samples
                )
                durations.extend([100] * (len(samples) - 1) + [900])
    finally:
        if writer:
            writer.close()
    if not total:
        raise ValueError("No paired blocked recordings")
    if gif:
        previews[0].save(
            gif,
            save_all=True,
            append_images=previews[1:],
            duration=durations,
            loop=0,
            optimize=False,
        )
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mp4", type=Path, help="Full synchronized flights")
    parser.add_argument("--gif", type=Path, help="Closest early RGB clearance and final results")
    parser.add_argument(
        "--matte",
        action="store_true",
        help="Show both RGB models under matte lighting with ToF PPO and depth YOPO",
    )
    print(movie(**vars(parser.parse_args())), "paired routes")
