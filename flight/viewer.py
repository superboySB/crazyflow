"""Fly the published policy and export a standalone replay of measured poses and RGB."""

import argparse
import base64
import hashlib
import json
import subprocess
from functools import cache, partial
from io import BytesIO
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull

from gap_jepa import actor, glass_data, narrow_data, pulse_holdout
from zuanfeng import physics as ph
from zuanfeng import task

from . import sealed3, shapes, sim, stage

BATCH = 256
DEFAULT = Path("flight/results/glass/jepa-63.npz")
DEMO = [140, 91, 47, 143, 94]
BASE = "#071523"
PANEL = "#102336"
LINE = "#254158"
TEXT = "#f1f8fd"
QUIET = "#95b1c6"
LED = "#56e3f0"
GOLD = "#ffc564"
HOT = "#ff786c"
MINT = "#7ae3af"
S = 2
W, H = 1280, 720


def record(weights: Path, ids: list[int], domain: float, split: str = "glass-test") -> list[dict]:
    """Preserve the native batch, sensor keys and physical integration of the evaluation."""
    if split in ("pilot", "test"):
        split = "glass-" + split
    if split in ("glass-pilot", "glass-test"):
        split_name = "pilot" if split == "glass-pilot" else "test"
        corpus = glass_data.plans(split_name)
        key_seed, names, base = glass_data.ENVIRONMENT[split_name], glass_data.NAMES, 0
    elif split == "pulse-test":
        corpus = pulse_holdout.plans()
        key_seed, names, base = pulse_holdout.SIMULATION, pulse_holdout.NAMES, 23
    elif split == "narrow":
        corpus = narrow_data.plans()
        key_seed, names, base = narrow_data.SIMULATION, narrow_data.NAMES, 27
    elif split == "previous":
        corpus = sealed3.gates()
        key_seed, names, base = sealed3.ENVIRONMENT, sealed3.NAMES, 19
    else:
        raise ValueError(f"Unsupported split {split}")
    size = len(corpus["pos"])
    if not ids or any(not 0 <= i < size for i in ids):
        raise ValueError(f"Scene IDs must be in [0, {size})")
    p = actor.load(weights)
    trace = {}
    for start in sorted({i // BATCH * BATCH for i in ids}):
        rows = tuple(sorted({i - start for i in ids if start <= i < start + BATCH}))
        key = jax.random.fold_in(jax.random.key(key_seed), start)
        plans = {
            k: jnp.asarray(corpus[k][start : start + BATCH])
            for k in ("pos", "vel", "vertices", "nverts", "disc")
            if k in corpus
        }
        fly = jax.jit(
            partial(shapes.fly, size=BATCH, mode="gap", record_states=True, camera_rows=rows)
        )
        out = fly(p, key, plans, domain=domain)
        scene, outline, _ = sim.setup(key, BATCH, plans, domain)
        overlap, clearance = shapes.boundary(
            out["states"], scene.roll, outline, disc=plans.get("disc")
        )
        state = jnp.concatenate([scene.initial[None], out["states"]])
        for slot, row in enumerate(rows):
            i = start + row
            x = state[:, row]
            if not bool(out["valid"][row]):
                raise ValueError(f"Invalid simulation in scene {i}")
            active = np.flatnonzero(np.asarray(overlap[:, row])) + 1
            clearance_mm = np.asarray(clearance[:, row]) * 1000
            minimum = float(out["clearance"][row]) * 1000 if active.size else None
            worst = int(active[clearance_mm[active - 1].argmin()]) if active.size else None
            if worst is not None:
                np.testing.assert_allclose(minimum, clearance_mm[worst - 1], atol=0.002)
            gate = corpus["vertices"][i, : corpus["nverts"][i]]
            disc = corpus["disc"][i] if "disc" in corpus else np.zeros(3)
            if disc[2] > 0:
                theta = np.arange(128) * np.pi / 64
                gate = disc[:2] + disc[2] * np.column_stack((np.cos(theta), np.sin(theta)))
            trace[i] = dict(
                model=weights.stem,
                sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                id=i,
                domain=domain,
                family=names[corpus["family"][i] - base],
                split=split,
                seed=key_seed,
                shape_seed=int(corpus["shape_seed"]),
                gate=gate,
                disc=disc,
                state=np.asarray(x),
                rotation=np.asarray(ph.rotation(x)),
                attitude=np.rad2deg(np.asarray(ph.angles(x))),
                camera=np.asarray(out["rgb"][:, slot]),
                active=active,
                margin=np.r_[np.nan, clearance_mm],
                minimum=minimum,
                worst=worst,
                success=bool(out["success"][row]),
            )
    return [trace[i] for i in ids]


@cache
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """Use fonts shipped by Matplotlib even on slim Docker images."""
    from matplotlib import get_data_path

    path = (
        Path(get_data_path())
        / "fonts"
        / "ttf"
        / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    )
    return ImageFont.truetype(str(path), size * S)


FAMILY = {
    "triangle": "Triangle",
    "circle": "Circle",
    "square": "Square",
    "convex": "Convex shard",
    "concave": "Concave shard",
}


def render(d: dict, t: int, live: stage.Stage, chapter: str) -> Image.Image:
    """Frame a shaded external view beside the sensor and the physical collision test."""
    image = Image.new("RGB", (W * S, H * S), BASE)
    draw = ImageDraw.Draw(image)

    def text(
        x: float,
        y: float,
        label: str,
        size: int = 16,
        ink: str = TEXT,
        bold: bool = False,
        right: bool = False,
    ) -> None:
        draw.text(
            (round(x * S), round(y * S)),
            label,
            fill=ink,
            font=font(size, bold),
            anchor="rm" if right else "lm",
        )

    def rect(x: float, y: float, w: float, h: float, color: str, r: float = 0) -> None:
        draw.rounded_rectangle((x * S, y * S, (x + w) * S, (y + h) * S), r * S, fill=color)

    def dot(x: float, y: float, r: float, ink: str) -> None:
        draw.ellipse(((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S), fill=ink)

    x = d["state"][t]
    roll, pitch = d["attitude"][t, :2]
    gate = d["gate"]
    overlap = t in d["active"]
    prior = d["active"][d["active"] <= t]
    worst = float(d["margin"][prior].min()) if len(prior) else None
    contact = worst is not None and worst <= 0
    status, color = (
        ("CONTACT", HOT)
        if contact
        else ("PASS", MINT)
        if t == 192 and d["success"]
        else ("FAILED", HOT)
        if t == 192
        else ("CROSSING", GOLD)
        if overlap
        else ("EXIT", MINT)
        if len(prior)
        else ("APPROACH", LED)
    )
    # Series and shot number use the same position for every shape.
    rect(22, 21, 6, 38, LED, 2)
    text(42, 33, "CRAZYFLOW", 19, TEXT, True)
    text(42, 55, "GAP FLIGHT", 14, QUIET, True)
    rect(210, 20, 2, 40, LINE)
    text(240, 41, chapter, 17, LED, True)
    title = FAMILY.get(d["family"], d["family"].replace("-", " ").title())
    text(331, 41, title, 31 if len(title) < 19 else 22, TEXT, True)
    text(880, 41, d["model"] + f"   /   #{d['id']:04d}", 17, QUIET, False, True)
    rect(900, 22, 358, 36, PANEL, 9)
    dot(921, 40, 5, color)
    text(938, 41, status, 15, color, True)
    text(1244, 41, "150 Hz    /    SIM", 14, QUIET, True, True)

    # The front view remains fixed in world coordinates. An off-panel indicator
    # points to the projected centre when the aircraft is too far from the opening.
    rect(900, 82, 358, 350, PANEL, 10)
    rect(900, 448, 358, 178, PANEL, 10)
    text(918, 108, "FRONT VIEW", 15, TEXT, True)
    text(1240, 108, "Y / Z", 14, QUIET, True, True)
    text(918, 473, "ONBOARD RGB", 15, TEXT, True)
    text(1240, 473, "80 × 60   /   25 Hz", 14, QUIET, True, True)
    for j, (name, value) in enumerate(
        [
            ("Speed", f"{np.linalg.norm(x[7:10]):.2f} m/s"),
            ("Roll", f"{roll:+.1f}°"),
            ("Pitch", f"{pitch:+.1f}°"),
        ]
    ):
        text(1095, 516 + j * 39, name, 15, QUIET)
        text(1240, 516 + j * 39, value, 16, TEXT, True, True)
    rect(916, 127, 326, 251, BASE, 4)
    panel = image.crop((916 * S, 127 * S, 1242 * S, 378 * S))
    section = ImageDraw.Draw(panel)
    ext = gate.max(0) - gate.min(0)
    center = (gate.max(0) + gate.min(0)) / 2
    z = min(279 / ext[0], 215 / ext[1])

    def project(p: np.ndarray) -> np.ndarray:
        return ((p - center) * -z + [163, 125.5]) * S

    for i in range(-12, 13):
        mark = 0.05 * i * z
        for a, b in (
            ((163 + mark, 0), (163 + mark, 251)),
            ((0, 125.5 + mark), (326, 125.5 + mark)),
        ):
            section.line((np.asarray([a, b]) * S).ravel().tolist(), fill="#183247", width=S)
    section.polygon(project(gate).ravel().tolist(), fill="#155063", outline=LED, width=2 * S)
    corners = np.array([[a, b, c] for a in [-1, 1] for b in [-1, 1] for c in [-1, 1]]) * np.asarray(
        task.BOX
    )
    yz = (corners @ d["rotation"][t].T + x[:3])[:, 1:]
    hull = project(yz[ConvexHull(yz).vertices])
    section.polygon(
        hull.ravel().tolist(),
        fill="#9a4d47" if contact else "#93612d",
        outline=HOT if contact else GOLD,
        width=2 * S,
    )
    at = project(x[1:3])
    delta = at / S - [163, 125.5]
    ratio = (np.abs(delta) / [149, 112]).max()
    if ratio > 1:
        v = delta / np.linalg.norm(delta)
        n = np.array([-v[1], v[0]])
        tip = delta / ratio + [163, 125.5]
        pts = np.array([tip, tip - 13 * v - 7 * n, tip - 13 * v + 7 * n])
        section.polygon((pts * S).ravel().tolist(), fill=GOLD)
    else:
        section.ellipse((*list(at - 3 * S), *list(at + 3 * S)), fill=TEXT)
    image.paste(panel, (916 * S, 127 * S))
    rect(920, 400, 21, 3, LED)
    text(949, 402, "Opening", 14)
    rect(1080, 395, 17, 12, GOLD, 2)
    text(1106, 402, "Body envelope", 14)
    text(22, 662, f"{t / 150:.3f} s", 25, TEXT, True)
    text(22, 691, f"Step   {t:03d} / 192", 14, QUIET)
    # Neutral colours count movement. Gold marks the exact overlap window.
    left, span = 185, 692
    rect(left, 680, span, 5, LINE, 2)
    rect(left, 680, round(span * t / 192), 5, LED, 2)
    if len(d["active"]):
        rect(left + span * d["active"][0] / 192, 677, span * np.ptp(d["active"]) / 192, 11, GOLD, 2)
    dot(left + span * t / 192, 682, 7, TEXT)
    text(left, 655, "ENTRY CAMERA" if t <= live.cross else "EXIT CAMERA", 14, QUIET, True)
    text(880, 655, f"Wall offset   {x[0]:+.3f} m", 16, TEXT, False, True)
    rect(900, 651, 1, 49, LINE)
    text(922, 674, "Min. clearance", 16, QUIET)
    text(1253, 674, "—" if worst is None else f"{worst:+.1f} mm", 26, color, True, True)
    image = image.resize((W, H), Image.Resampling.LANCZOS)
    image.paste(live.frame(t), (22, 82))
    image.paste(
        Image.fromarray(d["camera"][min(t // 6, 31)]).resize((160, 120), Image.Resampling.NEAREST),
        (918, 493),
    )
    return image


def _cadence(d: dict) -> list[int]:
    """30 fps edit using recorded ticks, with slow motion only near the wall."""
    crossing = int(np.argmin(np.abs(d["state"][:, 0])))
    ticks = [0] * 5
    for t in range(193):
        if abs(t - crossing) <= 15 or t in d["active"]:
            ticks.extend([t] * (2 if t in d["active"] else 1))
        elif t % 3 == 0:
            ticks.append(t)
        if t == d["worst"]:
            ticks.extend([t] * 11)
    return ticks + [192] * 14


def _preview(movie: Path, target: Path) -> None:
    """Use the same closed-loop footage in the lightweight multi-scene preview."""
    import imageio_ffmpeg

    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(movie),
            "-filter_complex",
            "fps=8,scale=608:342:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=160:stats_mode=diff[p];"
            "[b][p]paletteuse=dither=none:diff_mode=rectangle",
            "-loop",
            "0",
            str(target),
        ],
        check=True,
    )


def export(flights: list[dict], out: Path, stride: int, gif: bool, mp4: bool = False) -> None:
    """Create a portable player and optional edited movie with all selected episodes."""
    import imageio_ffmpeg

    out.mkdir(exist_ok=True, parents=True)
    groups = []
    writer = None
    if gif or mp4:
        writer = subprocess.Popen(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-framerate",
                "30",
                "-i",
                "pipe:0",
                "-an",
                "-codec:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "17",
                "-preset",
                "fast",
                "-threads",
                "4",
                "-movflags",
                "+faststart",
                str(out / "flight.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for j, d in enumerate(flights):
            ticks = sorted(set(range(0, 193, stride)) | set(d["active"].tolist()) | {192})
            group = {
                k: d[k]
                for k in (
                    "model",
                    "id",
                    "family",
                    "domain",
                    "minimum",
                    "worst",
                    "sha256",
                    "success",
                    "split",
                    "seed",
                    "shape_seed",
                )
            }
            group.update(ticks=ticks, frames=[])
            groups.append(group)
            movie_ticks = _cadence(d) if writer else []
            with stage.Stage(d) as live:
                for t in sorted(set(ticks) | set(movie_ticks)):
                    frame = render(d, t, live, f"{j + 1:02d} / {len(flights):02d}")
                    if t in ticks:
                        buffer = BytesIO()
                        frame.save(buffer, format="WEBP", quality=89, method=2)
                        group["frames"].append(base64.b64encode(buffer.getvalue()).decode("ascii"))
                    if writer and t in movie_ticks:
                        pixels = frame.tobytes()
                        for _ in range(movie_ticks.count(t)):
                            writer.stdin.write(pixels)
            np.savez_compressed(
                out / f"scene-{d['id']:04d}.npz",
                movie_ticks=np.asarray(movie_ticks, dtype=np.int32),
                **{key: value for key, value in d.items() if value is not None},
            )
            print(
                d["model"],
                d["id"],
                d["family"],
                "success",
                d["success"],
                "minimum mm",
                d["minimum"],
                flush=True,
            )
    finally:
        if writer is not None:
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError("Video encoder failed")
    if gif:
        _preview(out / "flight.mp4", out / "flight.gif")
    template = Path(__file__).with_name("viewer.html").read_text()
    data = json.dumps(groups, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path = out / "index.html"
    path.write_text(template.replace("__FLIGHT_DATA__", data.replace("<", r"\u003c")))
    print("Open", path, flush=True)


def main() -> None:
    """Run one policy on the same batches as the benchmark."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, default=DEFAULT)
    p.add_argument(
        "--ids", type=int, nargs="+", help="Scene IDs in the selected split (zero-based)"
    )
    p.add_argument(
        "--split",
        choices=("glass-pilot", "glass-test", "pilot", "test", "previous", "pulse-test", "narrow"),
        default="glass-test",
    )
    p.add_argument("--domain", type=float, choices=(0.25, 1.0), default=0.25)
    p.add_argument(
        "--stride",
        type=int,
        choices=(1, 3, 6),
        default=3,
        help="Player sampling stride outside the overlap interval",
    )
    p.add_argument("--mp4", action="store_true", help="Add a combined 720p movie")
    p.add_argument(
        "--gif", action="store_true", help="Also export MP4 and a compact GIF of the same flights"
    )
    p.add_argument("--out", type=Path, default=Path("outputs/viewer"))
    args = p.parse_args()
    ids = args.ids or (DEMO if args.split in ("test", "glass-test") else [0, 1, 2, 3, 4])
    samples = record(args.weights, ids, args.domain, args.split)
    export(samples, args.out, args.stride, args.gif, args.mp4)


if __name__ == "__main__":
    main()
