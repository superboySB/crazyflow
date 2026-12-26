"""Render a physical-time GIF and optional MP4 of the recorded flight samples, headlessly."""

import argparse
import re
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from .viewer import HEIGHT, HFOV, VFOV, read_flight

SIZE = (1440, 810)
MAP = (842, 602)
CAM = (516, 338)
CYAN, GOLD, LILAC, RED = "#79e6e7", "#ffbd67", "#c2b0fc", "#ff8277"
INK, DIM, BG, PANEL = "#f2f7fa", "#9db3c6", "#09131d", "#112432"
ANGLES = np.linspace(0, 2 * np.pi, 25)
RING = np.column_stack([np.cos(ANGLES), np.sin(ANGLES), np.zeros_like(ANGLES)])
TX, TY = np.tan(np.deg2rad([HFOV, VFOV]) / 2)
NAMES = {
    "track": "Tracking",
    "orbit": "Orbit",
    "powerloop": "Powerloop",
    "corkscrew": "Corkscrew",
    "approach": "Approach",
}


@lru_cache
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Use Matplotlib's bundled fonts even in a minimal container."""
    root = Path(matplotlib.get_data_path()) / "fonts/ttf"
    return ImageFont.truetype(root / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def _bounds(cx: float, cy: float, radius: float, origin, rot, size):
    """Conservative pixel rectangle of the full cylinder in camera coordinates."""
    center = np.array([cx, cy, HEIGHT / 2]) - origin
    depth, left, up = center @ rot
    # Support radius of a cylinder along each camera axis.
    dz, dx, dy = radius * np.hypot(rot[0], rot[1]) + HEIGHT / 2 * abs(rot[2])
    near, far = max(depth - dz, 1e-6), depth + dz
    if far <= 0:
        return None

    def axis(pos, extent, focal, count):
        a, b = pos - extent, pos + extent
        hi = b / (near if b >= 0 else far)
        lo = a / (near if a < 0 else far)
        start = max(0, int(count / 2 * (1 - hi / focal)) - 1)
        end = min(count, int(count / 2 * (1 - lo / focal)) + 2)
        return slice(start, end)

    u = axis(left, dx, TX, size[0])
    v = axis(up, dy, TY, size[1])
    return (v, u) if u.stop > u.start and v.stop > v.start else None


def camera(row: np.ndarray, rot: np.ndarray, obs: list, viewport=CAM) -> Image.Image:
    """Ray cast the body-mounted +X camera against the ground and capped cylinders."""
    w, h = viewport
    ox, oy, oz = row[:3]
    col = (1 - (np.arange(w, dtype=np.float32) + 0.5) * 2 / w) * TX
    line = (1 - (np.arange(h, dtype=np.float32) + 0.5) * 2 / h) * TY
    front, left, up = rot.T.astype(np.float32)
    x, y, z = (
        front[:, None, None]
        + col[None, None, :] * left[:, None, None]
        + line[None, :, None] * up[:, None, None]
    ).astype(np.float32)
    a = x * x + y * y
    t = np.where(z < 0, -oz / np.minimum(z, -1e-6), 1e6)
    f = np.sqrt(np.clip(z / np.sqrt(a + z * z), 0, 1))
    u, v = ox + t * x, oy + t * y
    d = np.minimum(abs(u - np.rint(u)), abs(v - np.rint(v)))
    grid = np.maximum(0, 1 - d / (0.008 + t * TX / w)) * 45 / (1 + 0.006 * t**2)
    tile = 6 * ((np.floor(u) + np.floor(v)) % 2)
    rgb = np.stack(
        [
            np.where(z < 0, base + grid + tile, horizon - delta * f)
            for base, horizon, delta in [(29, 173, 147), (57, 203, 132), (69, 213, 107)]
        ],
        axis=-1,
    )
    cap = np.where((oz > HEIGHT) & (z < 0), (HEIGHT - oz) / np.minimum(z, -1e-6), np.inf)
    for cx, cy, radius in obs:
        region = _bounds(cx, cy, radius, row[:3], rot, viewport)
        if region is None:
            continue
        dx, dy = cx - ox, cy - oy
        b = dx * x[region] + dy * y[region]
        det = b**2 - a[region] * (dx**2 + dy**2 - radius**2)
        root = np.sqrt(np.maximum(0, det))
        safe = np.maximum(a[region], 1e-12)
        near = (b - root) / safe
        top = (near < cap[region]) & (cap[region] < (b + root) / safe)
        depth = np.where(top, cap[region], near)
        level = (oz + depth * z[region]) / HEIGHT
        hit = (det >= 0) & (depth > 0) & (depth < t[region]) & (top | ((level >= 0) & (level <= 1)))
        if not hit.any():
            continue
        t[region][hit] = depth[hit]
        band = (abs(level[hit] - 0.87) < 0.025) | (abs(level[hit] - 0.09) < 0.02)
        shade = 0.55 + 0.38 / radius * (
            (depth[hit] * x[region][hit] - dx) * 0.6 + (depth[hit] * y[region][hit] - dy) * 0.8
        )
        color = np.where(band[:, None], [244, 168, 102], [106, 139, 167])
        rgb[region][hit] = color * np.where(top[hit], 0.94, shade)[:, None]
    fog = np.where(t < 1e6, t / (t + 16), 0)
    rgb += (np.array([173, 203, 213]) - rgb) * fog[..., None]
    image = Image.fromarray(rgb.astype(np.uint8))
    if viewport != CAM:
        image = image.resize(CAM, Image.Resampling.BILINEAR)
        w, h = CAM
    draw = ImageDraw.Draw(image, "RGBA")
    for frac in [1 / 3, 2 / 3]:
        draw.line((w * frac, 0, w * frac, h), "#ffffff38")
        draw.line((0, h * frac, w, h * frac), "#ffffff38")
    if row[-2] and not row[-1]:
        fx, fy, fz = rot.T @ (row[21:24] - row[:3])
        sx, sy = w / 2 * (1 - fy / fx / TX), h / 2 * (1 - fz / fx / TY)
        r = np.clip(0.06 * w / (2 * TX * fx), 8, 20)
        draw.circle((sx, sy), r + 5, outline="#fff4ca", width=2)
        draw.circle((sx, sy), r, fill=GOLD, outline="#39200e", width=2)
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        seg = [(w / 2 + dx * k, h / 2 + dy * k) for k in (7, 21)]
        draw.line(seg, "#12232d98", 5)
        draw.line(seg, "#e5fdff", 2)
    return image


class Shot:
    """Draw all frames of a clip with the same orthographic world projection."""

    def __init__(self, flight: dict, start: float, seconds: float):
        """Select valid samples and fit an equal-scale view to the shot."""
        self.flight = flight
        self.dt = flight["dt"]
        if not np.isclose(self.dt, 0.02):
            raise ValueError("Preview requires the 50 Hz CTBR recording")
        self.first = round(start / self.dt)
        stop = self.first + round(seconds / self.dt)
        self.frames = flight["frames"][self.first : stop]
        if start < 0 or seconds <= 0 or not len(self.frames):
            raise ValueError("Clip must include at least one valid frame")
        self.rotation = Rotation.from_quat(self.frames[:, 3:7]).as_matrix()
        # A nearly side-on view shows the powerloop. An oblique view reveals axial travel.
        style = flight["style"]
        az = {"corkscrew": 0.88, "powerloop": 0.25}.get(style, 0.54)
        el = {"corkscrew": 0.33, "powerloop": 0.18, "orbit": 0.85}.get(style, 0.53)
        if style != "orbit":
            axis = self.rotation[0, :, 0]
            az += np.arctan2(axis[1], axis[0])
        self.matrix = np.array(
            [
                [np.cos(az), np.sin(az), 0],
                [np.sin(az) * np.sin(el), -np.cos(az) * np.sin(el), -np.cos(el)],
            ]
        )
        columns = [0, 21, 24] if flight["has_ref"] else [0, 21]
        paths = np.stack([self.frames[:, k : k + 3] for k in columns])
        projected = paths @ self.matrix.T
        lo, hi = projected.min((0, 1)), projected.max((0, 1))
        self.scale = min((MAP - np.array([118, 142])) / np.maximum(hi - lo, 1.5))
        self.origin = np.array(MAP) / 2 - (lo + hi) / 2 * self.scale
        projected = self.project(paths)
        self.xyz, self.subject = projected[:2]
        self.reference = projected[2] if flight["has_ref"] else []
        self.traces = [list(map(tuple, pts)) for pts in (self.subject, self.xyz)]
        self.background = self.scene()

    def project(self, point: np.ndarray) -> np.ndarray:
        """Project one or more 3D world positions."""
        return point @ self.matrix.T * self.scale + self.origin

    def scene(self) -> Image.Image:
        """Cache the grid, obstacles, future tracks and reference."""
        image = Image.new("RGB", MAP, PANEL)
        draw = ImageDraw.Draw(image, "RGBA")
        center = self.frames[len(self.frames) // 2, :3].round()
        step = 1 if self.scale > 32 else 2
        for offset in range(-40, 41, step):
            for axis in [0, 1]:
                ends = np.zeros((2, 3))
                ends[:, axis] = center[axis] + offset
                ends[:, 1 - axis] = center[1 - axis] + np.array([-40, 40])
                draw.line(list(map(tuple, self.project(ends))), "#294050", 1)
        for x, y, radius in self.flight["obstacles"]:
            bottom = self.project(RING * radius + [x, y, 0])
            top = self.project(RING * radius + [x, y, HEIGHT])
            for ring in [bottom, top]:
                draw.polygon(list(map(tuple, ring)), "#b7cada1f", "#9eb9cd73", 2)
            for i in [bottom[:, 0].argmin(), bottom[:, 0].argmax()]:
                draw.line([tuple(bottom[i]), tuple(top[i])], "#9eb9cd73", 2)
        # Show the recorded future samples as a dim backdrop.
        draw.line(self.traces[0], "#765f44", 3)
        draw.line(self.traces[1], "#387079", 4)
        for i in range(0, len(self.reference), 6):
            draw.line(list(map(tuple, self.reference[i : i + 4])), LILAC, 2)
        return image

    def map_frame(self, i: int) -> Image.Image:
        """Render the true body attitude and world trajectories up to sample i."""
        rot = self.rotation[i]
        scene = self.background.copy()
        draw = ImageDraw.Draw(scene, "RGBA")
        p, q = self.xyz[i], self.subject[i]
        draw.line(self.traces[0][: i + 1], GOLD, 4)
        draw.line(self.traces[1][: i + 1], CYAN, 6)
        draw.line([tuple(p), tuple(q)], "#ffd89887", 2)
        draw.circle(tuple(q), 15, "#ffbd6725", GOLD, 3)
        draw.circle(tuple(q), 6, GOLD)
        # The drone symbol is enlarged, preserving all body axes and rotor plane normals.
        front, left, up = rot.T @ self.matrix.T * 29
        draw.line([tuple(p), tuple(p + up * 1.5)], LILAC, 4)
        draw.line([tuple(p), tuple(p + front * 2.2)], CYAN, 4)
        rim = 0.42 * (RING @ rot.T @ self.matrix.T) * 29
        for a in [-1, 1]:
            for b in [-1, 1]:
                hub = p + (a * front + b * left) * 0.66
                draw.line([tuple(p), tuple(hub)], INK, 5)
                draw.polygon(list(map(tuple, rim + hub)), "#203644ce", CYAN if a > 0 else DIM, 3)
        nose = np.array([p + front * 0.73, p - 0.4 * (front - left), p - 0.4 * (front + left)])
        draw.polygon(list(map(tuple, nose)), "#1b8186", INK, 2)
        return scene

    def frame(self, i: int, current: int, total: int, *, viewport=CAM) -> Image.Image:
        """Render sample i without interpolating the flight state."""
        r = self.frames[i]
        image = Image.new("RGB", SIZE, BG)
        image.paste(self.map_frame(i), (28, 100))
        image.paste(camera(r, self.rotation[i], self.flight["obstacles"], viewport), (896, 100))
        draw = ImageDraw.Draw(image)
        draw.text((29, 49), "Crazyflow", CYAN, font(38, True), anchor="lm")
        title = NAMES.get(self.flight["style"], self.flight["style"])
        draw.text((292, 49), title, INK, font(38, True), anchor="lm")
        policy = self.flight["policy"] or ("" if self.flight["has_ref"] else "Direct CTBR")
        if policy:
            switch = re.fullmatch(r"(.+)\+([^+]+)@([0-9.]+)s", policy)
            if switch:
                policy = (
                    switch[1]
                    if (self.first + i) * self.dt < float(switch[3])
                    else switch[2] + " · follow"
                )
            tagline = policy if len(policy) <= 20 else policy[:19] + "…"
            size = min(24, int(24 * 300 / max(draw.textlength(tagline, font(24, True)), 1)))
            draw.text((614, 51), tagline, LILAC, font(size, True), anchor="lm")
        seed, episode = self.flight["seed"], self.flight["episode"]
        key = f"{current:02d} / {total:02d}     SEED {seed}    EP {episode}"
        draw.text((1410, 52), key, DIM, font(25), anchor="rm")
        draw.rectangle((896, 438, 1411, 701), fill=PANEL)
        state, color = ("OCCLUDED", GOLD) if r[-1] else ("VISIBLE", CYAN)
        if not r[-2]:
            state, color = "OUT OF VIEW", RED
        draw.text((919, 478), "FPV", INK, font(25, True), anchor="lm")
        draw.text((1387, 478), state, color, font(24, True), anchor="rm")
        draw.line((919, 510, 1387, 510), "#284452", 2)
        values = [
            ("Height", f"{r[2]:.2f} m"),
            ("Speed", f"{np.linalg.norm(r[7:10]):.2f} m/s"),
            ("Subject distance", f"{np.linalg.norm(r[21:24] - r[:3]):.2f} m"),
        ]
        for j, (name, value) in enumerate(values):
            y = 547 + 56 * j
            draw.text((919, y), name, DIM, font(25), anchor="lm")
            draw.text((1387, y), value, INK, font(27, True), anchor="rm")
        legend = [(30, "Flight", CYAN), (205, "Subject", GOLD)]
        if self.flight["has_ref"]:
            legend.append((399, "Guide", LILAC))
        for x, name, color in legend:
            draw.line((x, 754, x + 37, 754), color, 4)
            draw.text((x + 51, 753), name, INK, font(24), anchor="lm")
        time = (i + self.first) * self.dt
        draw.text((870, 753), f"{time:.2f} s", INK, font(27, True), anchor="rm")
        draw.line((896, 754, 1411, 754), "#293e4f", 6)
        draw.line((896, 754, 896 + 515 * (i + 1) / len(self.frames), 754), CYAN, 6)
        return image


def _palette() -> Image.Image:
    # Share all colors between frames. Adaptive per-frame palettes cause text and grid shimmer
    # and may drop small but salient details such as the orange subject marker.
    ramps = [
        ("#1a476a", "#adcbd5", 34),
        ("#1d3945", "#adcbd5", 26),
        ("#10202e", "#5a86a2", 16),
        (BG, INK, 22),
        (PANEL, DIM, 18),
        (PANEL, CYAN, 18),
        (PANEL, GOLD, 16),
        (PANEL, LILAC, 12),
        (PANEL, RED, 10),
        ("#452916", "#fff4ca", 12),
    ]
    colors = np.concatenate(
        [np.linspace(ImageColor.getrgb(a), ImageColor.getrgb(b), n) for a, b, n in ramps]
    )
    palette = Image.new("P", (1, 1))
    palette.putpalette(colors.astype(np.uint8).tobytes())
    return palette


def export(shots: list[Shot], out: Path, mp4: Path | None = None) -> None:
    """Write a 12.5 FPS GIF and optionally a 25 FPS H.264 clip at twice the resolution."""
    if not shots:
        raise ValueError("No clips supplied")
    if out.suffix.lower() != ".gif" or (mp4 and mp4.suffix.lower() != ".mp4"):
        raise ValueError("Use --out file.gif and optionally --mp4 file.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    if mp4:
        import imageio_ffmpeg

        mp4.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio_ffmpeg.write_frames(
            str(mp4), SIZE, fps=25, codec="libx264", quality=8, macro_block_size=2
        )
        writer.send(None)
    frames, durations = [], []
    palette = _palette()
    try:
        for current, shot in enumerate(shots, 1):
            for sample in range(0, len(shot.frames), 2 if writer else 4):
                image = shot.frame(sample, current, len(shots))
                if writer:
                    writer.send(image.tobytes())
                if sample % 4 == 0:
                    durations.append(min(4, len(shot.frames) - sample) * 20)
                    small = image.resize((720, 405), Image.Resampling.LANCZOS)
                    frames.append(small.quantize(palette=palette, dither=Image.Dither.NONE))
    finally:
        if writer:
            writer.close()
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def main() -> None:
    """Build the preview from the supplied flights in argument order."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path("outputs/flight.gif"))
    p.add_argument("--mp4", type=Path)
    p.add_argument("--start", type=float, nargs="+")
    p.add_argument("--seconds", type=float, nargs="+")
    args = p.parse_args()
    n = len(args.episodes)
    for option in (args.start, args.seconds):
        if option and len(option) not in (1, n):
            p.error("provide one value or one per input file")
    shots = []
    for i, path in enumerate(args.episodes):
        flight = read_flight(path)
        start = args.start[i % len(args.start)] if args.start else 0.0
        duration = 7.0 if flight["style"] == "orbit" else 3.0
        if args.seconds:
            duration = args.seconds[i % len(args.seconds)]
        shots.append(Shot(flight, start, duration))
    export(shots, args.out, args.mp4)
    print(f"{len(shots)} clips → {args.out}")


if __name__ == "__main__":
    main()
