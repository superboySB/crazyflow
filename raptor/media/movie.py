"""Three independent MuJoCo views synchronized by the original telemetry clock."""

from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from . import FPS, Trace
from .camera import WIDTH, Camera

BG = "#080f1b"
PANEL = "#122134"
TEXT = "#f0f5ff"
SOFT = "#a6bcd2"
GRID = "#30465c"
REF = "#ffac56"
STOP = "#ff8185"
COLORS = ("#52dfd4", "#b3a3ff", "#aadd68")
SIZE = (1920, 1080)


@lru_cache(None)
def font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    """Cache the two typefaces included in the Docker image."""
    suffix = "-Bold" if bold else ""
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{suffix}.ttf", size)


def text(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    s: str,
    px: int = 20,
    color: str = SOFT,
    bold: bool = False,
    anchor: str = "lm",
    limit: int = 0,
) -> None:
    """Draw a label with optional automatic width fitting."""
    while limit and px > 14 and font(px, bold).getlength(s) > limit:
        px -= 1
    d.text((x, y), s, fill=color, font=font(px, bold), anchor=anchor)


def dot(d: ImageDraw.ImageDraw, xy: tuple, radius: int, color: str, edge: str = "") -> None:
    """Draw a disk with an optional contrasting edge."""
    x, y = xy
    d.ellipse((x - radius, y - radius, x + radius, y + radius), color, edge or None, 3)


def line(d: ImageDraw.ImageDraw, xy: np.ndarray, color: str, width: int) -> None:
    """Draw a continuous two-dimensional path if two or more points exist."""
    if len(xy) >= 2:
        d.line(xy.ravel().tolist(), color, width=width, joint="curve")


def segments(valid: np.ndarray) -> list[slice]:
    """Continuous telemetry intervals. Missing samples never become lines."""
    boundaries = np.diff(np.r_[False, valid, False].astype(int))
    return [
        slice(a, b) for a, b in zip(*[np.where(boundaries == v)[0] for v in (1, -1)], strict=True)
    ]


def nice(value: float) -> float:
    """Round up a positive axis limit for easy reading."""
    unit = 10.0 ** np.floor(np.log10(max(0.1, value)))
    return float(np.ceil(value / unit * 2) * unit / 2)


class Layout:
    """Precompute scales over the score window and reuse the same axes for every method."""

    def __init__(self, h: Trace, methods: list[int]) -> None:
        """Build the time and position scales for one case."""
        self.h, self.methods = h, methods
        self.stop = h.stops
        self.start = 0 if (self.stop[methods] <= h.start).any() else h.start
        self.src = slice(self.start, h.end + 1)
        self.n = h.end - self.start + 1
        self.angle, self.stats = h.phases(), h.metrics()
        self.error = (h.pos - h.targets) * 100
        self.freeze: dict[int, Image.Image] = {}
        valid = h.valid[methods, self.src]
        xy = np.vstack(
            (h.targets[:, self.src, :2].reshape(-1, 2), h.pos[methods, self.src, :2][valid])
        )
        self.center = (xy.max(0) + xy.min(0)) / 2
        self.scale = min(302 / max(0.5, np.ptp(xy[:, 0])), 151 / max(0.25, np.ptp(xy[:, 1])))
        limits = np.abs(self.error[methods, self.src, 2][valid])
        self.zmax = nice(max(1, limits.max(initial=0)))
        self.axis = np.linspace(0, 1, self.n)
        self.paths = [segments(h.valid[j, self.src]) for j in methods]
        self.base = self.background()

    def background(self) -> Image.Image:
        """Draw the static dashboard before actual telemetry is visible."""
        out = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(out)
        text(d, 32, 32, "CRAZYFLOW     /     CF21B_500      •      MUJOCO REPLAY", 17, SOFT, True)
        text(d, 32, 78, "Figure eight", 35, TEXT, True)
        text(d, 301, 78, "/", 35, GRID)
        text(d, 337, 78, self.h.title, 31, TEXT, limit=920)
        text(d, 1276, 42, "SAMPLE TIME", 17, SOFT, True)
        d.rounded_rectangle((1276, 81, 1888, 87), 3, GRID)
        for i, j in enumerate(self.methods):
            x = 32 + 624 * i
            c = COLORS[i]
            d.rounded_rectangle((x, 124, x + WIDTH - 1, 1019), 20, PANEL)
            d.rounded_rectangle((x + 19, 144, x + 25, 173), 3, c)
            text(d, x + 41, 159, self.h.methods[j], 28, TEXT, True, limit=345)
            text(d, x + 407, 159, "3D", 17, SOFT, True)
            text(d, x + 20, 527, "XY TRACK", 18, SOFT, True)
            gap = min(0.5, 108 / self.scale)
            length = round(self.scale * gap)
            d.line((x + 338 - length, 528, x + 338, 528), SOFT, 2)
            for xx in (x + 338 - length, x + 338):
                d.line((xx, 524, xx, 532), SOFT, 2)
            text(d, x + 329 - length, 527, f"{gap:g} m", 16, SOFT, anchor="rm")
            d.line((x + 362, 519, x + 362, 710), GRID, 1)
            text(d, x + 383, 527, "MOTOR RPM", 18, SOFT, True)
            for m, label in enumerate(("FR", "RR", "RL", "FL")):
                text(d, x + 383, 566 + 42 * m, label, 17, SOFT, True)
                d.rounded_rectangle((x + 416, 561 + 42 * m, x + 515, 571 + 42 * m), 4, GRID)
            d.line((x + 20, 732, x + 587, 732), GRID, 1)
            text(d, x + 20, 760, "Z ERROR", 18, SOFT, True)
            text(d, x + 586, 760, "cm", 17, SOFT, anchor="rm")
            for sign in (1, 0, -1):
                y = 833 - sign * 48
                label = f"{sign * self.zmax:+g}" if sign else "0"
                text(d, x + 74, y, label, 16, SOFT, anchor="rm", limit=62)
                d.line((x + 86, y, x + 586, y), GRID if sign else "#53718a", 1)
            d.line((x + 20, 909, x + 587, 909), GRID, 1)
            for u, label in enumerate(("3D RMSE", "Z RMSE", "CMD TV")):
                text(d, x + 20 + u * 194, 939, label, 17, SOFT, True)
        dot(d, (40, 1052), 7, REF)
        text(d, 58, 1052, "Reference", 19)
        for i, c in enumerate(COLORS):
            dot(d, (207 + i * 16, 1052), 6, c)
        text(d, 258, 1052, "Flight", 19)
        d.line((371, 1052, 407, 1052), SOFT, 7)
        d.line((393, 1042, 393, 1062), TEXT, 3)
        text(d, 420, 1052, "RPM  /  command marker", 19)
        text(
            d,
            1888,
            1052,
            "Bottom row   •   running scores across valid samples",
            19,
            SOFT,
            anchor="rm",
        )
        return out

    def map(self, i: int, j: int, k: int) -> Image.Image:
        """Render a twofold supersampled plan view at equal X and Y scale."""
        h = self.h
        tile = Image.new("RGB", (684, 364), PANEL)
        d = ImageDraw.Draw(tile)
        c = COLORS[i]

        def uv(a: np.ndarray) -> np.ndarray:
            return (a - self.center) * [self.scale * 2, -self.scale * 2] + [342, 182]

        o = uv(np.zeros(2))
        d.line((0, o[1], 684, o[1]), GRID, 2)
        d.line((o[0], 4, o[0], 360), GRID, 2)
        line(d, uv(h.targets[j, self.src, :2]), REF, 5)
        flight = uv(h.pos[j, self.start : k + 1, :2])
        for part in self.paths[i]:
            line(d, flight[part], c, 7)
        p = uv(h.targets[j, k, :2])
        if self.stop[j] <= k and self.stop[j] > self.start:
            dot(d, flight[self.stop[j] - self.start - 1], 16, STOP, TEXT)
        if h.valid[j, k]:
            d.line([tuple(p), tuple(flight[-1])], TEXT, 3)
        dot(d, p, 13, REF, PANEL)
        if h.valid[j, k]:
            dot(d, flight[-1], 15, c, TEXT)
        return tile.resize((342, 182), Image.Resampling.LANCZOS)

    def plot(self, i: int, j: int, k: int) -> Image.Image:
        """Draw signed vertical error on the common time axis, ending at sample k."""
        plot = Image.new("RGBA", (1032, 224))
        d = ImageDraw.Draw(plot)
        t = 16 + 1000 * self.axis[: k + 1 - self.start]
        z = self.error[j, self.start : k + 1, 2]
        xy = np.column_stack((t, 112 - 96 * z / self.zmax))
        if self.start != self.h.start:
            edge = 16 + 1000 * self.axis[self.h.start - self.start]
            d.line((edge, 6, edge, 218), REF, 2)
        d.line((t[-1], 6, t[-1], 218), SOFT, 2)
        for part in self.paths[i]:
            line(d, xy[part], COLORS[i], 6)
        if self.h.valid[j, k]:
            dot(d, xy[-1], 10, COLORS[i])
        elif self.stop[j] <= k and self.stop[j] > self.start:
            dot(d, xy[self.stop[j] - self.start - 1], 11, STOP)
        return plot.resize((516, 112), Image.Resampling.LANCZOS)

    def stopped(
        self, out: Image.Image, d: ImageDraw.ImageDraw, camera: Camera, j: int, x: int
    ) -> None:
        """Freeze only the last live sample and label the first invalid timestamp."""
        first = int(self.stop[j])
        if first and j not in self.freeze:
            view = camera.view(self.h, j, first - 1, self.angle[j, first - 1], (0.8, 0.2, 0.2))
            self.freeze[j] = Image.blend(view, Image.new("RGB", view.size, BG), 0.55)
        if j in self.freeze:
            out.paste(self.freeze[j], (x, 193))
        d.rectangle((x + 395, 132, x + 590, 181), PANEL)
        text(d, x + 587, 159, "TERMINATED", 22, STOP, True, "rm")
        when = (first - self.h.start) * self.h.dt
        warning = f"STOP  {when:+.2f} s" + ("   /   WARM-UP" if when < 0 else "")
        d.rounded_rectangle((x + 105, 432, x + 503, 479), 10, BG)
        text(d, x + 304, 455, warning, 22, STOP, True, "mm")

    def frame(self, k: int, camera: Camera) -> Image.Image:
        """Compose one output frame from sample k for every selected method."""
        h = self.h
        out = self.base.copy()
        d = ImageDraw.Draw(out)
        seconds = (k - h.start) * h.dt
        score_length = h.score.sum() * h.dt
        text(d, 1888, 42, f"{seconds:05.2f}  /  {score_length:.2f} s", 29, TEXT, True, "rm")
        progress = (k - self.start + 1) / self.n
        d.rounded_rectangle((1276, 81, 1276 + 612 * progress, 87), 3, COLORS[0])
        for i, j in enumerate(self.methods):
            c = COLORS[i]
            x = 32 + 624 * i
            if self.stop[j] <= k:
                self.stopped(out, d, camera, j, x)
            elif h.valid[j, k]:
                e = self.error[j, k]
                text(d, x + 587, 159, f"{np.linalg.norm(e):.1f} cm", 24, c, True, "rm", 139)
                color = tuple(v / 255 for v in ImageColor.getrgb(c))
                view = camera.view(h, j, k, self.angle[j, k], color)
                out.paste(view, (x, 193))
                q = h.quat[j, k]
                angle = np.degrees(np.arccos(np.clip(1 - 2 * np.dot(q[:2], q[:2]), -1, 1)))
                for left, label in ((14, f"TILT   {angle:.1f}°"), (447, f"Z   {e[2]:+.1f} cm")):
                    d.rounded_rectangle((x + left, 450, x + left + 146, 485), 8, BG)
                    text(d, x + left + 73, 468, label, 18, TEXT, True, "mm", 134)
                for m, rpm in enumerate(h.rpm[j, k]):
                    y = 566 + 42 * m
                    bar, tick = np.clip([rpm, h.cmd[j, k, m]], 0, h.rpm_max) * 99 / h.rpm_max
                    d.rounded_rectangle((x + 416, y - 5, x + 416 + bar, y + 5), 4, c)
                    d.line((x + 416 + tick, y - 10, x + 416 + tick, y + 10), TEXT, 3)
                    text(d, x + 588, y, f"{rpm:.0f}", 18, TEXT, True, "rm")
            else:
                d.rectangle((x, 193, x + WIDTH - 1, 496), "#1f2d3c")
                text(d, x + 304, 345, "NO VALID SAMPLE", 24, REF, True, "mm")
            out.paste(self.map(i, j, k), (x + 9, 542))
            plot = self.plot(i, j, k)
            out.paste(plot, (x + 78, 777), plot)
            if self.stop[j] <= k:
                d.rectangle((x + 16, 918, x + 590, 1002), PANEL)
                text(d, x + 304, 955, "NO FULL-LENGTH SCORE", 22, STOP, True, "mm")
                text(
                    d,
                    x + 304,
                    987,
                    "Tracking stopped at the last valid pose",
                    17,
                    SOFT,
                    anchor="mm",
                )
                continue
            if k < h.start:
                d.rectangle((x + 16, 918, x + 590, 1002), PANEL)
                text(d, x + 304, 956, "WARM-UP", 22, REF, True, "mm")
                text(d, x + 304, 987, "Scoring begins at 0.00 s", 17, SOFT, anchor="mm")
                continue
            for u, value in enumerate(self.stats[j, k]):
                unit = "/s" if u == 2 else " cm"
                digits = 4 if u == 2 else 2
                label = f"{value:.{digits}f}{unit}" if np.isfinite(value) else "—"
                text(d, x + 20 + 194 * u, 979, label, 28, c, True, limit=184)
        return out


def render(h: Trace, path: Path, preview: bool, methods: list[int]) -> None:
    """Render independent H.264 streams and a sampled, accelerated GIF."""
    layout = Layout(h, methods)
    writer = imageio_ffmpeg.write_frames(
        str(path),
        SIZE,
        fps=FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        macro_block_size=1,
        output_params=["-threads", "3", "-crf", "19", "-movflags", "+faststart"],
        quality=None,
    )
    frames = []
    camera = Camera()
    writer.send(None)
    try:
        for index, k in enumerate(h.frames(warmup=layout.start != h.start)):
            image = layout.frame(k, camera)
            writer.send(image.tobytes())
            if preview and index % 4 == 0:
                thumb = image.resize((720, 405), Image.Resampling.LANCZOS)
                if not frames:
                    # Reserve accent shades for paths that are absent on the first frame.
                    palette = thumb.quantize(colors=190)
                    reserve = [
                        round(bg + (fg - bg) * t)
                        for color in (*COLORS, REF, TEXT, SOFT)
                        for t in np.linspace(0.1, 1, 11)
                        for fg, bg in zip(
                            ImageColor.getrgb(color), ImageColor.getrgb(PANEL), strict=True
                        )
                    ]
                    palette.putpalette(palette.getpalette()[: 190 * 3] + reserve)
                frames.append(thumb.quantize(palette=palette, dither=Image.Dither.NONE))
    finally:
        writer.close()
        camera.close()
    if frames:
        frames[0].save(
            path.parent / "preview.gif",
            save_all=True,
            append_images=frames[1:],
            optimize=False,
            duration=80,
            loop=0,
        )
