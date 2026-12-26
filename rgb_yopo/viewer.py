"""Export Crazyflow planner recordings as offline HTML, MP4 and GIF."""

import argparse
import base64
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

MAX_BOXES = 512


def display_boxes(boxes: np.ndarray, trace: np.ndarray, closest: int) -> np.ndarray:
    """Bound the drawing workload for dense PLY proxies, without recomputing any metric."""
    if len(boxes) <= MAX_BOXES:
        return boxes
    keep = np.zeros(len(boxes), bool)
    # Preserve major structures and the closest proxy at the critical instant.
    keep[np.argsort(-np.prod(boxes[:, 3:6], axis=1), kind="stable")[:64]] = True
    samples = np.append(np.linspace(0, len(trace) - 1, 63, dtype=int), closest)
    for p in trace[samples, :3]:
        delta = np.abs(boxes[:, :3] - p) - boxes[:, 3:6]
        distance = np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(axis=1), 0)
        keep[distance.argmin()] = True
    remaining = np.flatnonzero(~keep)
    order = np.lexsort(boxes[remaining, :3].T[::-1])
    ids = np.linspace(0, len(order) - 1, MAX_BOXES - int(keep.sum()), dtype=int)
    keep[remaining[order[ids]]] = True
    return boxes[keep]


def read_flight(path: Path) -> dict:
    """Validate one unpadded flight before rendering any outputs."""
    with np.load(path, allow_pickle=False) as data:
        f = {k: str(data[k].item()) for k in ("scene", "mode", "result")}
        f["seed"] = int(data["seed"].item())
        f["camera"] = str(data["camera"].item()) if "camera" in data else ""
        f["speed"] = float(data["speed"].item()) if "speed" in data else None
        ticks = data["ticks"] if "ticks" in data else None
        t = len(data["time"])
        rgb = data["rgb"]
        paths = data["paths"]
        if not t or paths.ndim != 4 or min(paths.shape[1:3]) < 1:
            raise ValueError(f"{path}: expected nonempty [frames,candidates,samples,3] paths")
        if rgb.ndim != 4 or rgb.shape[0] != t or rgb.shape[3] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"{path}: expected uint8 [frames,height,width,3] rgb")
        if min(rgb.shape[1:3]) <= 0 or max(rgb.shape[1:3]) > 4096:
            raise ValueError(f"{path}: RGB dimensions must be in 1..4096")
        n, m = paths.shape[1:3]
        f.update(rgb=rgb, n=n, samples=m)
        for key, shape in {
            "time": (t,),
            "goal": (3,),
            "boxes": (len(data["boxes"]), 9),
            "state": (t, 17),
            "paths": (t, n, m, 3),
            "choice": (t,),
            "costs": (t, n),
            "scores": (t, n),
            "clearance": (t,),
        }.items():
            a = paths if key == "paths" else data[key]
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"{path}: expected finite {key} with shape {shape}")
            f[key] = a
    if (np.diff(f["time"]) <= 0).any():
        raise ValueError(f"{path}: time must be strictly increasing")
    if (np.linalg.norm(f["state"][:, 3:7], axis=1) < 1e-6).any():
        raise ValueError(f"{path}: invalid state quaternion")
    choice = f["choice"]
    if choice.dtype.kind not in "ui" or choice.min() < 0 or choice.max() >= n:
        raise ValueError(f"{path}: choice must index a candidate")
    if (f["scores"] < 0).any() or (f["scores"] > 1).any():
        raise ValueError(f"{path}: scores must be probabilities")
    if (f["boxes"][:, 3:6] < 0).any():
        raise ValueError(f"{path}: negative box half width")
    f["boxes"] = f["boxes"][(f["boxes"][:, 3:6] > 0).all(axis=1)]
    f["time"] = f["time"].astype(float) - f["time"][0]
    # Keep exact first contact and the minimum over *all* physical ticks. The camera
    # only records planning instants, so also retain a mapping back to those samples.
    track = np.column_stack((f["state"], f["clearance"]))
    if ticks is not None:
        if (
            ticks.ndim != 2
            or ticks.shape[1] != 18
            or len(ticks) < t - 1
            or not np.isfinite(ticks).all()
        ):
            raise ValueError(f"{path}: expected finite ticks with shape [K,18]")
        track = np.vstack((track[0], ticks))
        f["trace_time"] = np.linspace(0, f["time"][-1], len(track))
        idx = np.rint(f["time"] * len(ticks) / max(f["time"][-1], 1e-8)).astype(int)
        if (
            not np.allclose(f["trace_time"][idx], f["time"], atol=1e-6)
            or not np.allclose(track[idx, :3], f["state"][:, :3], atol=1e-5)
            or not np.allclose(track[idx, 17], f["clearance"], atol=1e-6)
        ):
            raise ValueError(f"{path}: ticks do not align with the camera poses")
    else:
        idx = np.arange(t)
        f["trace_time"] = f["time"]
    f["tick"] = idx
    f["trace"] = np.column_stack(
        (track[:, :3], np.linalg.norm(track[:, 7:10], axis=1), track[:, 17])
    )
    f["closest"] = int(track[:, 17].argmin())
    f["nearest"] = int(np.searchsorted(idx, f["closest"]))
    f["boxes_total"] = len(f["boxes"])
    f["boxes"] = display_boxes(f["boxes"], f["trace"], f["closest"])
    return f


def encode(f: dict) -> dict:
    """Lossless RGB sprite sheets and one little-endian float32 array of polylines."""
    out = {
        k: a.tolist() if isinstance(a, np.ndarray) else a
        for k, a in f.items()
        if k not in ("paths", "rgb")
    }
    out["paths"] = base64.b64encode(f["paths"].astype("<f4").tobytes()).decode("ascii")
    rgb = f["rgb"]
    t, h, w, _ = rgb.shape
    cols = min(4096 // w, int(np.ceil(np.sqrt(t * h / w))))
    tiles = cols * (4096 // h)
    out.update(width=w, height=h, columns=cols, tiles=tiles, rgb=[])
    for start in range(0, t, tiles):
        batch = rgb[start : start + tiles]
        rows = (len(batch) + cols - 1) // cols
        sheet = np.zeros((rows * cols, h, w, 3), np.uint8)
        sheet[: len(batch)] = batch
        sheet = (
            sheet.reshape(rows, cols, h, w, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(rows * h, cols * w, 3)
        )
        buf = io.BytesIO()
        Image.fromarray(sheet).save(buf, format="WEBP", lossless=True, method=3)
        out["rgb"].append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return out


def build(paths: list[Path], out: Path):
    """Create one self-contained replay. The filename and source paths are never interpolated."""
    if not paths or out.suffix.lower() != ".html":
        raise ValueError("Supply at least one episode and an HTML output path")
    payload = [encode(read_flight(path)) for path in paths]
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("/*__FLIGHTS__*/", text), encoding="utf-8")


SIZE = (1600, 900)
BG, PANEL, INK, DIM = "#080f18", "#101d2b", "#eff6fb", "#a3b8cd"
CYAN, GOLD, LILAC, RED = "#60e5d2", "#ffbe66", "#b9a7ff", "#ff8b85"


@lru_cache
def font(size, bold=False):
    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(Path(matplotlib.get_data_path()) / "fonts/ttf" / name, size)


def label(draw, x, y, value, size=24, color=INK, *, bold=False, anchor="lm"):
    draw.text((x, y), value, color, font(size, bold), anchor=anchor)


def pairs(points):
    return list(map(tuple, points))


class Shot:
    """Project the logged geometry once per clip and overlay time-dependent telemetry."""

    def __init__(self, f):
        self.f = f
        self.time = f["time"]
        state = f["state"]
        self.rot = Rotation.from_quat(state[:, 3:7]).as_matrix()
        self.speed = np.linalg.norm(state[:, 7:10], axis=1)
        self.base = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(self.base)
        label(d, 36, 53, "Crazyflow", 36, CYAN, bold=True)
        label(d, 272, 54, "RGB YOPO", 33, bold=True)
        settings = [f["scene"].upper(), f["mode"].upper(), f["camera"].upper()]
        if f["speed"]:
            settings.append(f"{f['speed']:g} m/s")
        label(d, 540, 54, "   /   ".join(v for v in settings if v), 22, DIM)
        label(d, 1564, 54, f"SEED {f['seed']}", 23, DIM, anchor="rm")
        d.rectangle((36, 100, 955, 619), fill=PANEL)
        d.rectangle((980, 100, 1563, 619), fill=PANEL)
        d.rectangle((36, 640, 955, 863), fill=PANEL)
        d.rectangle((980, 640, 1563, 863), fill=PANEL)
        label(d, 1000, 482, "ONBOARD RGB", 22, bold=True)
        label(d, 1543, 482, f"{f['rgb'].shape[2]} × {f['rgb'].shape[1]}", 22, DIM, anchor="rm")
        d.line((1000, 511, 1543, 511), "#29415a", 2)
        for j, name in enumerate(("Speed", "Clearance", "To goal")):
            label(d, 1000 + j * 188, 540, name, 21, DIM)
        label(d, 1000, 676, "PLAN COST", 22, bold=True)
        self.background()
        for x, name, color in [
            (58, "Flight", CYAN),
            (225, "Selected", GOLD),
            (427, "Candidates", LILAC),
        ]:
            d.line((x, 588, x + 39, 588), color, 4)
            label(d, x + 53, 588, name, 22)
        for y, data, color, tag in [
            (698, f["trace"][:, 3], CYAN, "Speed"),
            (797, f["trace"][:, 4], GOLD, "Clearance"),
        ]:
            label(d, 58, y, tag, 22, color)
            d.rectangle((205, y - 37, 931, y + 37), fill="#0c1824")
            points = self.chart_points(data, y)
            if len(points) > 1:
                d.line(pairs(points), color, 3, joint="curve")
            if tag == "Clearance":
                d.circle(tuple(points[f["closest"]]), 6, RED if data.min() <= 0 else GOLD, PANEL, 2)

    def chart_points(self, data, y):
        lo, hi = min(0, data.min()), max(0.01, data.max())
        x = 205 + 726 * self.f["trace_time"] / max(self.time[-1], 1e-6)
        return np.stack((x, y + 30 - 60 * (data - lo) / (hi - lo)), axis=-1)

    def project(self, p):
        return np.asarray(p) @ self.axes.T * self.scale + self.shift

    def background(self):
        f = self.f
        az, el = -0.36, 0.78
        c, s = np.cos(az), np.sin(az)
        self.axes = np.array([[c, s, 0], [s * np.sin(el), -c * np.sin(el), -np.cos(el)]])
        points = np.vstack((f["state"][:, :3], f["goal"])) @ self.axes.T
        lo, hi = points.min(0), points.max(0)
        self.scale = min(np.array([765, 310]) / np.maximum(hi - lo, 4))
        self.shift = np.array([460, 228]) - self.scale * (hi + lo) / 2
        self.map = Image.new("RGB", (920, 458), "#102636")
        d = ImageDraw.Draw(self.map, "RGBA")
        for i in range(-24, 25):
            for a, b in [((i, -24, 0), (i, 24, 0)), ((-24, i, 0), (24, i, 0))]:
                d.line(pairs(self.project([a, b])), "#2b4658" if i else "#426375", 1)
        eye = [s * np.cos(el), -c * np.cos(el), np.sin(el)]
        signs = np.sign(eye)
        corners = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        for box in sorted(f["boxes"], key=lambda b: b[:3] @ eye):
            projected = self.project(box[:3] + corners * box[3:6])
            alpha = 0.24 if max(box[3:5]) > 4 else 1.0
            rgb = box[6:] * 155 + [60, 83, 109]
            for face, brightness in enumerate((0.75, 0.87, 1.08)):

                def color(v, a):
                    return (*np.clip(rgb * v, 0, 255).astype(int), int(a * alpha))

                pts = projected[corners[:, face] == signs[face]][[0, 1, 3, 2]]
                d.polygon(
                    pairs(pts), fill=color(brightness, 127), outline=color(1.15, 176), width=2
                )
        self.track = self.project(f["trace"][:, :3])
        self.paths = self.project(f["paths"])
        goal = tuple(self.project(f["goal"]))
        d.circle(goal, 12, "#1323309a", "#e2faf7", 3)
        d.circle(goal, 4, "#e2faf7")
        label(d, goal[0], goal[1] - 31, "GOAL", 18, bold=True, anchor="mm")
        d.circle(tuple(self.track[0]), 6, CYAN, "#132330", 2)

    def airframe(self, d, i):
        p = self.track[self.f["tick"][i]]
        m = self.rot[i].T @ self.axes.T * 21
        circle = np.linspace(0, 2 * np.pi, 28)
        ring = 0.43 * np.stack((np.cos(circle), np.sin(circle)), axis=-1) @ m[:2]
        for a, b in ((1, -1), (-1, -1), (-1, 1), (1, 1)):
            hub = p + 0.68 * (a * m[0] + b * m[1])
            d.line(pairs([p, hub]), "#051019", 8)
            d.line(pairs([p, hub]), "#c9dae6", 5)
            center = hub + 0.12 * m[2]
            rim = CYAN if a == 1 else "#b1c5d8"
            d.polygon(pairs(center + ring), fill="#0c1b29db", outline=rim, width=2)
            d.circle(tuple(center), 2, rim)
        shell = np.array([[0.72, 0], [-0.4, 0.43], [-0.25, 0], [-0.4, -0.43]])
        d.polygon(pairs(p + shell @ m[:2]), "#169d95", "#edfffb", 2)

    def frame(self, i):
        f = self.f
        screen = self.base.copy()
        d = ImageDraw.Draw(screen)
        panel = self.map.copy()
        view = ImageDraw.Draw(panel, "RGBA")
        chosen = int(f["choice"][i])
        if i:
            track = pairs(self.track[: f["tick"][i] + 1])
            view.line(track, "#0b1727", 7, joint="curve")
            view.line(track, CYAN, 4, joint="curve")
        for k, pts in enumerate(self.paths[i]):
            if k != chosen:
                view.line(pairs(pts), LILAC + "82", 2, joint="curve")
                view.circle(tuple(pts[-1]), 3, LILAC + "a0")
        selected = self.paths[i, chosen]
        view.line(pairs(selected), "#10192a", 7, joint="curve")
        view.line(pairs(selected), GOLD, 4, joint="curve")
        view.circle(tuple(selected[-1]), 6, GOLD)
        self.airframe(view, i)
        if f["boxes_total"] > len(f["boxes"]):
            view.rectangle((0, 0, 350, 42), fill="#080f18dd")
            label(view, 15, 21, f"BOX SAMPLE   {len(f['boxes'])} / {f['boxes_total']}", 20)
        screen.paste(panel, (36, 100))
        label(d, 930, 588, f"{self.time[i]:.2f} s", 24, bold=True, anchor="rm")
        label(
            d,
            1300,
            54,
            f["result"].upper(),
            24,
            CYAN if f["result"] == "success" else RED,
            bold=True,
            anchor="rm",
        )
        rgb = Image.fromarray(f["rgb"][i])
        w, h = rgb.size
        scale = min(584 / w, 350 / h)
        rgb = rgb.resize((round(w * scale), round(h * scale)), Image.Resampling.NEAREST)
        screen.paste(rgb, (1272 - rgb.width // 2, 275 - rgb.height // 2))
        distance = np.linalg.norm(f["state"][i, :3] - f["goal"])
        label(d, 1000, 584, f"{self.speed[i]:.2f} m/s", 26, CYAN, bold=True)
        label(
            d,
            1188,
            584,
            f"{f['clearance'][i]:.3f} m",
            26,
            GOLD if f["clearance"][i] > 0 else RED,
            bold=True,
        )
        label(d, 1376, 584, f"{distance:.2f} m", 26, bold=True)
        x = 205 + 726 * self.time[i] / max(self.time[-1], 1e-6)
        d.line((x, 661, x, 834), "#e0f7f5", 2)
        cost = f["costs"][i]
        label(
            d,
            1543,
            676,
            f"#{chosen}   /   score {100 * f['scores'][i, chosen]:.1f}%",
            22,
            GOLD,
            bold=True,
            anchor="rm",
        )
        cols = 5 if f["n"] == 15 else min(f["n"], int(np.ceil(np.sqrt(f["n"] * 2.3))))
        dx, dy = 550 / cols, 150 / np.ceil(f["n"] / cols)
        for k, cost_k in enumerate(cost):
            x = 1000 + k % cols * dx
            y = 705 + k // cols * dy
            value = 1 - (cost_k - cost.min()) / max(np.ptp(cost), 1e-8)
            fill = tuple((np.array([20, 43, 63]) + value * np.array([25, 46, 51])).astype(int))
            active = k == chosen
            d.rounded_rectangle(
                (x, y, x + dx - 8, y + dy - 8), 5, fill, GOLD if active else None, 3
            )
            label(
                d,
                x + (dx - 8) / 2,
                y + (dy - 8) / 2,
                f"{cost_k:.2f}",
                22,
                GOLD if active else INK,
                bold=active,
                anchor="mm",
            )
        return screen


def samples(f, seconds=None, near=False):
    """Resample irregular decision times at 10 Hz using a zero-order hold."""
    t = f["time"]
    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("seconds must be positive and finite")
    duration = min(t[-1], seconds) if seconds is not None else t[-1]
    event = f["trace_time"][f["closest"]]
    start = np.clip(event - duration / 2, 0, t[-1] - duration) if near else 0
    # Include the final observation even when termination was between camera ticks.
    count = int(np.ceil(duration * 10 - 1e-5))
    times = start + np.minimum(np.arange(count + 1) / 10, duration)
    return np.searchsorted(t, times + 1e-6, side="right") - 1


def movie(paths, *, mp4=None, gif=None, seconds=None, near=False):
    """Write 10 Hz recordings in physical time, optionally centered on minimum clearance."""
    if not paths or not (mp4 or gif):
        raise ValueError("Supply recordings and at least one media output")
    for path, suffix in [(mp4, ".mp4"), (gif, ".gif")]:
        if path:
            if path.suffix.lower() != suffix:
                raise ValueError(f"Expected {suffix} file")
            path.parent.mkdir(exist_ok=True, parents=True)
    writer = None
    if mp4:
        import imageio_ffmpeg

        writer = imageio_ffmpeg.write_frames(
            str(mp4), SIZE, fps=10, codec="libx264", quality=8, macro_block_size=2
        )
        writer.send(None)
    frames = []
    try:
        for path in paths:
            shot = Shot(read_flight(path))
            ids = samples(shot.f, seconds, near)
            if gif:
                # Build one adaptive palette per scene to avoid flicker and preserve highlights.
                montage = Image.new("RGB", (200, 113 * 6))
                for j, i in enumerate(np.linspace(0, len(ids) - 1, 6, dtype=int)):
                    montage.paste(shot.frame(ids[i]).resize((200, 113)), (0, 113 * j))
                palette = montage.quantize(colors=256)
            for i in ids:
                frame = shot.frame(i)
                if writer:
                    writer.send(frame.tobytes())
                if gif:
                    small = frame.resize((800, 450), Image.Resampling.LANCZOS)
                    frames.append(small.quantize(palette=palette, dither=Image.Dither.NONE))
    finally:
        if writer:
            writer.close()
    if gif:
        frames[0].save(
            gif, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=False
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, help="Full offline HTML replay")
    parser.add_argument("--mp4", type=Path, help="1600 × 900 H.264 recording")
    parser.add_argument("--gif", type=Path, help="800 × 450 animated preview")
    parser.add_argument(
        "--seconds", type=float, help="Maximum time span per clip, only for MP4/GIF"
    )
    parser.add_argument(
        "--near", action="store_true", help="Center clips on the smallest clearance"
    )
    args = parser.parse_args()
    if not (args.mp4 or args.gif):
        if args.seconds is not None or args.near:
            parser.error("--seconds and --near apply only to MP4 and GIF")
        args.out = args.out or Path("outputs/rgb-yopo.html")
    if args.near and args.seconds is None:
        parser.error("--near needs --seconds")
    if args.out:
        build(args.episodes, args.out)
    if args.mp4 or args.gif:
        movie(args.episodes, mp4=args.mp4, gif=args.gif, seconds=args.seconds, near=args.near)
    print(len(args.episodes), "flights →", *[p for p in (args.out, args.mp4, args.gif) if p])


if __name__ == "__main__":
    main()
