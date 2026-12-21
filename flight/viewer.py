"""Fly the published policy and export a standalone replay of measured poses and RGB."""

import argparse
import base64
import hashlib
import json
from functools import cache, partial
from io import BytesIO
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull

from gap_jepa import actor, narrow_data, pulse_holdout
from zuanfeng import physics as ph
from zuanfeng import task

from . import sealed3, shapes, sim

BATCH = 256
DEFAULT = Path("flight/results/pulse/field-63.npz")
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
W, H = 1000, 552


def record(weights: Path, ids: list[int], domain: float, split: str = "previous") -> list[dict]:
    """Preserve the native batch, sensor keys and physical integration of the evaluation."""
    if split == "test":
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
    if not ids or any(not 0 <= i < sealed3.N for i in ids):
        raise ValueError(f"Scene IDs must be in [0, {sealed3.N})")
    p = actor.load(weights)
    trace = {}
    for start in sorted({i // BATCH * BATCH for i in ids}):
        rows = tuple(sorted({i - start for i in ids if start <= i < start + BATCH}))
        key = jax.random.fold_in(jax.random.key(key_seed), start)
        plans = {
            k: jnp.asarray(corpus[k][start : start + BATCH])
            for k in ("pos", "vel", "vertices", "nverts")
        }
        fly = jax.jit(
            partial(shapes.fly, size=BATCH, mode="gap", record_states=True, camera_rows=rows)
        )
        out = fly(p, key, plans, domain=domain)
        scene, outline, _ = sim.setup(key, BATCH, plans, domain)
        overlap, clearance = shapes.boundary(out["states"], scene.roll, outline)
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
            trace[i] = dict(
                model=weights.stem,
                sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                id=i,
                domain=domain,
                family=names[corpus["family"][i] - base],
                split=split,
                seed=key_seed,
                shape_seed=int(corpus["shape_seed"]),
                gate=corpus["vertices"][i, : corpus["nverts"][i]],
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


def render(d: dict, t: int) -> Image.Image:
    """Project the true 150 Hz pose and collision hull onto a cutaway and a gate view."""
    image = Image.new("RGB", (W * S, H * S), BASE)
    draw = ImageDraw.Draw(image)

    def text(
        x: float,
        y: float,
        label: str,
        size: int = 13,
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

    def line(points: np.ndarray | list, ink: str, width: float = 1) -> None:
        draw.line(
            (np.asarray(points) * S).ravel().tolist(),
            fill=ink,
            width=max(1, round(width * S)),
            joint="curve",
        )

    def polygon(points: np.ndarray, fill: str, outline: str | None = None, width: int = 1) -> None:
        draw.polygon((points * S).ravel().tolist(), fill=fill, outline=outline, width=width * S)

    def dot(at: np.ndarray, r: float, ink: str) -> None:
        draw.ellipse(tuple((np.tile(at, 2) + [-r, -r, r, r]) * S), fill=ink)

    def card(bounds: list[int]) -> None:
        draw.rounded_rectangle(
            tuple(np.array(bounds) * S), radius=13 * S, fill=PANEL, outline=LINE, width=1 * S
        )

    x = d["state"][t]
    roll, pitch = d["attitude"][t, :2]
    rot = d["rotation"][t]
    body = x[:3]
    path = d["state"][: t + 1, :3]
    gate = d["gate"]
    overlap = t in d["active"]
    prior = d["active"][d["active"] <= t]
    worst = float(d["margin"][prior].min()) if len(prior) else None
    contact = worst is not None and worst <= 0
    status, color = (
        ("CONTACT", HOT)
        if contact
        else ("CLEARED", MINT)
        if t == 192 and d["success"]
        else ("FAILED", HOT)
        if t == 192
        else ("CROSSING", GOLD)
        if overlap
        else ("EXIT", MINT)
        if len(prior)
        else ("APPROACH", LED)
    )
    text(21, 29, "CRAZYFLOW", 19, LED, True)
    text(178, 29, "/   GAP FLIGHT", 16, TEXT, True)
    text(345, 29, f"{d['model']}    ·    {d['family']}    /    #{d['id']:04d}", 15, QUIET)
    dot(np.array([846, 29]), 4, color)
    text(977, 29, status, 15, color, True, True)
    card([16, 57, 658, 481])
    card([671, 57, 983, 305])
    card([671, 317, 983, 481])

    # Track in oblique view. The translucent wall is deliberately drawn as a cutaway.
    plane = np.array([[0.766, -0.359], [-0.643, -0.429], [0.0, -0.829]])
    q = body @ plane
    rim = np.column_stack((np.zeros(len(gate)), gate))
    framing = np.vstack([rim @ plane, q - 0.085, q + 0.085])
    zoom = min(705, 552 / np.ptp(framing[:, 0]), 298 / np.ptp(framing[:, 1]))
    offset = np.array([337, 262]) - (framing.max(0) + framing.min(0)) * zoom / 2

    def project(points: np.ndarray | list) -> np.ndarray:
        return np.asarray(points) @ plane * zoom + offset

    # Clip the scene independently of the instrumentation.
    canvas = image
    image = Image.new("RGB", (W * S, H * S), "#0d2236")
    draw = ImageDraw.Draw(image)
    for j in range(-12, 13):
        step = j * 0.16
        gridcolor = LINE if j % 4 == 0 else "#163349"
        line(project([[-3, step, -0.37], [2, step, -0.37]]), gridcolor, 0.8)
        line(project([[step, -2, -0.37], [step, 2, -0.37]]), gridcolor, 0.8)
    edge = project(rim)
    plate = np.array([[0, -0.57, -0.37], [0, 0.57, -0.37], [0, 0.57, 0.49], [0, -0.57, 0.49]])
    polygon(project(plate), "#153749", "#30637a", 2)
    for j in range(-6, 7):
        line(project([[0, j * 0.08, -0.37], [0, j * 0.08, 0.49]]), "#1a4156", 0.7)
    for j in range(-4, 7):
        line(project([[0, -0.57, j * 0.08], [0, 0.57, j * 0.08]]), "#1a4156", 0.7)
    polygon(edge, "#081c2d")
    for i in range(len(rim)):
        a, b = rim[i - 1], rim[i]
        polygon(project([a, b, b + [0.008, 0, 0], a + [0.008, 0, 0]]), "#28788c")
    for width, ink in [(9, "#145a6f"), (4, "#24a7bc"), (2, "#84f5fd")]:
        line(np.vstack((edge, edge[0])), ink, width)
    for p in project(plate):
        dot(p, 4, "#43849a")
        dot(p, 2, "#0b2332")
    line(project([body, [*body[:2], -0.37]]), "#476379", 1)
    if len(path) > 1:
        line(project(path), "#69503b", 5)
        line(project(path), GOLD, 2)
        for p in project(path[::15]):
            dot(p, 3, GOLD)

    # Rotor discs and frame are rigidly attached to the measured body attitude.
    def local(points: np.ndarray | list) -> np.ndarray:
        return project(np.asarray(points) @ rot.T + body)

    hubs = np.array([[sx * 0.033, sy * 0.033, 0.004] for sx in (-1, 1) for sy in (-1, 1)])
    for hub in hubs:
        line(local([[0, 0, 0], hub]), "#061421", max(3, zoom * 0.016))
        line(local([[0, 0, 0], hub]), "#c2d6e4", max(2, zoom * 0.007))
    phi = np.arange(28) * (2 * np.pi / 28)
    disc = np.column_stack((np.cos(phi), np.sin(phi), np.zeros_like(phi))) * 0.030
    turns = (d["state"][:t, 13:17].sum(0) / 60 / 150) * np.array([1, -1, -1, 1])
    for j, hub in enumerate(hubs):
        ink = GOLD if j >= 2 else "#ebf4fd"
        polygon(local(hub + disc), "#324960", ink, 1)
        theta = turns[j] * np.pi * 2
        blade = 0.027 * np.array([np.cos(theta), np.sin(theta), 0])
        line(local([hub - blade, hub + blade]), ink, max(1, zoom * 0.003))
        dot(local(hub), max(2, zoom * 0.005), ink)
    polygon(
        local(
            [[0.031, 0, 0.009], [-0.016, 0.018, 0.009], [-0.027, 0, 0.009], [-0.016, -0.018, 0.009]]
        ),
        GOLD,
        "#462d21",
    )
    dot(local([0, 0, 0.011]), max(2, zoom * 0.006), "#212d39")
    canvas.paste(image.crop((17 * S, 92 * S, 657 * S, 433 * S)), (17 * S, 92 * S))
    image = canvas
    draw = ImageDraw.Draw(image)
    text(33, 75, "01   /   FLIGHT PATH", 14, TEXT, True)
    text(641, 75, "SIMULATION    ·    150 Hz", 12, QUIET, False, True)
    line([[35, 457], [60, 457]], GOLD, 3)
    text(69, 457, "Flight", 13)
    line([[138, 457], [163, 457]], LED, 3)
    text(174, 457, "Opening", 13)
    text(407, 457, "Min. clearance", 14, QUIET)
    text(640, 457, "—" if worst is None else f"{worst:+.1f} mm", 19, color, True, True)
    text(687, 76, "02   /   GATE VIEW", 14, TEXT, True)
    text(968, 76, "Y / Z", 12, QUIET, False, True)
    corners = np.array([[a, b, c] for a in [-1, 1] for b in [-1, 1] for c in [-1, 1]]) * np.asarray(
        task.BOX
    )
    yz = (corners @ rot.T + body)[:, 1:]
    hull = yz[ConvexHull(yz).vertices]
    bounds = np.vstack((gate, hull))
    z = min(277 / np.ptp(bounds[:, 0]), 181 / np.ptp(bounds[:, 1]))

    def front(points: np.ndarray) -> np.ndarray:
        return (points - (bounds.max(0) + bounds.min(0)) / 2) * [-z, -z] + [826, 192]

    polygon(front(gate), "#18505f", LED, 2)
    if len(path) > 1:
        projected = front(path[:, 1:])
        for p in projected[::9]:
            if 677 < p[0] < 976 and 98 < p[1] < 289:
                dot(p, 1.8, "#ae8860")
    polygon(front(hull), "#924d46" if contact else "#986438", HOT if contact else GOLD, 2)
    dot(front(body[1:]), 2.7, TEXT)
    text(687, 337, "03   /   RGB", 14, TEXT, True)
    text(968, 337, "80 × 60    ·    25 Hz", 12, QUIET, False, True)
    frame = min(t // 6, 31)
    camera = Image.fromarray(d["camera"][frame]).resize(
        (144 * S, 108 * S), Image.Resampling.NEAREST
    )
    image.paste(camera, (686 * S, 358 * S))
    for j, (name, value) in enumerate(
        [
            ("Speed", f"{np.linalg.norm(x[7:10]):.2f} m/s"),
            ("Roll", f"{roll:+.1f}°"),
            ("Pitch", f"{pitch:+.1f}°"),
        ]
    ):
        text(844, 373 + j * 38, name, 13, QUIET)
        text(970, 373 + j * 38, value, 14, TEXT, True, True)
    text(21, 515, f"{t / 150:.3f} s", 18, TEXT, True)
    line([[127, 515], [849, 515]], LINE, 5)
    line([[127, 515], [127 + 722 * t / 192, 515]], LED, 5)
    if len(d["active"]):
        line(
            [[127 + 722 * d["active"][0] / 192, 515], [127 + 722 * d["active"][-1] / 192, 515]],
            GOLD,
            5,
        )
    dot(np.array([127 + 722 * t / 192, 515]), 6, TEXT)
    text(978, 515, f"{t:03d} / 192", 16, QUIET, True, True)
    return image.resize((W, H), Image.Resampling.LANCZOS)


def export(flights: list[dict], out: Path, stride: int, gif: bool) -> None:
    """Write a portable player and, optionally, slow-motion GIF of the first selection."""
    out.mkdir(exist_ok=True, parents=True)
    groups = []
    for j, d in enumerate(flights):
        # Always render every wall-overlap tick, even with a coarse playback stride.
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
        shots = []
        indices = []
        for t in ticks:
            frame = render(d, t)
            buffer = BytesIO()
            frame.save(buffer, format="WEBP", quality=89, method=2)
            group["frames"].append(base64.b64encode(buffer.getvalue()).decode("ascii"))
            if j == 0 and gif and (t % 3 == 0 or t == d["worst"] or t == 192):
                shots.append(frame.quantize(colors=160, method=Image.Quantize.FASTOCTREE))
                indices.append(t)
        if shots:
            delays = [
                round((b - a) * 1000 / 150 / 0.25)
                for a, b in zip(indices, indices[1:], strict=False)
            ]
            delays.append(1150)
            if d["worst"] is not None:
                delays[indices.index(d["worst"])] += 540
            shots[0].save(
                out / "flight.gif",
                save_all=True,
                append_images=shots[1:],
                duration=delays,
                loop=0,
                disposal=2,
            )
        np.savez_compressed(
            out / f"scene-{d['id']:04d}.npz",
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
        "--ids", type=int, nargs="+", default=[3, 20], help="Zero-based scene IDs in selected split"
    )
    p.add_argument("--split", choices=("previous", "test", "narrow"), default="previous")
    p.add_argument("--domain", type=float, choices=(0.25, 1.0), default=0.25)
    p.add_argument("--stride", type=int, choices=(1, 3, 6), default=3)
    p.add_argument("--gif", action="store_true", help="Add a quarter-speed GIF of the first scene")
    p.add_argument("--out", type=Path, default=Path("outputs/viewer"))
    args = p.parse_args()
    samples = record(args.weights, args.ids, args.domain, args.split)
    export(samples, args.out, args.stride, args.gif)


if __name__ == "__main__":
    main()
