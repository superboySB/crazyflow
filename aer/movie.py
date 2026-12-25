"""Synchronized flight replay from paired, independently closed-loop Aer-JEPA traces.

Run `python -m aer.movie --flight traces.npz --pairs 0 1 2 4 --out replay.mp4`.
For each holdout layout use `python -m aer.movie --suite traces --rooms 0 1 --out suite.mp4`.
The higher resolution views are re-rendered from control poses at the same field of view.
The room plan and scores are offline annotations and never feed the policy.
Supply normal or unseen-language traces. Each pair must share the room and reset pose.
"""

from __future__ import annotations

import argparse
import math
from functools import lru_cache
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING

import av
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from aer.language import prompts
from aer.render import render
from aer.task import HZ, attitude

if TYPE_CHECKING:
    from collections.abc import Iterator

CANVAS = (1600, 900)
CAMERA = (588, 392)
LANES = (36, 976)
BG, PANEL, FIELD = "#071420", "#112434", "#0a1926"
INK, MUTED, LINE = "#f0f6fb", "#a1bbcb", "#304858"
MINT, GOLD = "#66e8c5", "#ffca72"
ACCENTS = ("#ff837a", "#69bcff")
DONE = {"S": "Arrived", "C": "Collision", "F": "Off target", "T": "Timeout"}
MONO = "Mono"
BOLD = "Bold"
PROMPTS = prompts()


@lru_cache(maxsize=32)
def _font(size: int, style: str) -> ImageFont.FreeTypeFont:
    spec = find_spec("matplotlib")
    if spec is not None and spec.origin:
        root = Path(spec.origin).parent / "mpl-data/fonts/ttf"
        font = root / ("DejaVuSans" + {MONO: "Mono", BOLD: "-Bold", "": ""}[style] + ".ttf")
        if font.exists():
            return ImageFont.truetype(str(font), size)
    return ImageFont.load_default(size=size)


def _text(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    size: int,
    color: str = INK,
    style: str = "",
    anchor: str = "lm",
) -> None:
    d.text((x, y), text, fill=color, font=_font(size, style), anchor=anchor)


def _validate(data: dict[str, np.ndarray], pairs: list[int]) -> None:
    n, steps, _ = data["action"].shape
    if data["scene"].shape not in ((n, 18), (n, 23), (n, 28)):
        raise ValueError(f"Expected {n} scenes with 18, 23 or 28 fields")
    for key, shape in {
        "initial": (n, 12),
        "goal": (n, 3),
        "instruction": (n,),
        "state": (n, steps + 1, 12),
        "action": (n, steps, 4),
        "stop": (n, steps),
        "length": (n,),
        "outcome": (n,),
    }.items():
        if data[key].shape != shape:
            raise ValueError(f"{key} expected {shape}")
    if len(pairs) != len(set(pairs)) or not pairs or min(pairs) < 0 or 2 * max(pairs) + 1 >= n:
        raise ValueError("Provide distinct pair IDs, numbered from zero")
    for pair in pairs:
        i = pair * 2
        for key in ("scene", "initial"):
            if not np.array_equal(data[key][i], data[key][i + 1]):
                raise ValueError(f"Pair {pair} has inconsistent {key}")
        ids = data["instruction"][i : i + 2]
        if ids[0] % 2 or ids[1] != ids[0] + 1 or ids[0] < 0 or ids[1] >= len(PROMPTS):
            raise ValueError(f"Pair {pair} must have matched red and blue prompts")
        room = data["scene"][i]
        ordered_y = room[3:5] if room[7] else room[3:5][::-1]
        if not np.allclose(data["goal"][i : i + 2, 1], ordered_y):
            raise ValueError(f"Pair {pair} has mismatched door colours and goals")
        for j in (i, i + 1):
            end = int(data["length"][j])
            if data["outcome"][j] not in DONE or not 1 <= end <= steps:
                raise ValueError(f"Unknown termination in row {j}")
            segment = data["state"][j, : end + 1]
            if not np.allclose(segment[0], data["initial"][j], atol=2e-5):
                raise ValueError(f"Reset mismatch in row {j}")
            commands = data["action"][j, :end]
            prob = data["stop"][j, :end]
            if (
                not np.isfinite(segment).all()
                or not np.all(np.abs(commands) <= 1)
                or not np.all((prob >= 0) & (prob <= 1))
            ):
                raise ValueError(f"Invalid samples in row {j}")


def _cabinets(scene: np.ndarray) -> list[np.ndarray]:
    """Use the same obstacle order for the map and its height legend."""
    return [scene[j : j + 5] for j in (8, *range(18, len(scene), 5)) if scene[j + 4] > 0]


def _legend(boxes: list[np.ndarray]) -> str:
    if not boxes:
        return "Open room"
    if len(boxes) == 3:
        return "   ".join(f"{name} {box[4]:.2f} m" for name, box in zip("ABC", boxes, strict=True))
    if len(boxes) == 2:
        return f"Cabinets   A {boxes[0][4]:.2f} m   B {boxes[1][4]:.2f} m"
    _, y, _, _, height = boxes[0]
    side = "Center" if abs(y) < 0.65 else ("Left" if y > 0 else "Right")
    return f"{side} cabinet  /  {height:.2f} m tall"


def _plan(scene: np.ndarray) -> tuple[float, float]:
    front, half = scene[:2]
    scale = min(274 / (2 * half), 286 / (front + 1))
    return scale, 376 + scale * (front - 1) / 2


def _map(d: ImageDraw.ImageDraw, pair: dict[str, np.ndarray], tick: int) -> None:
    scene = pair["scene"][0]
    scale, bottom = _plan(scene)
    front, half, _, left, right, width, _, red = scene[:8]

    def pixel(x: float, y: float) -> tuple[int, int]:
        return round(800 - scale * y), round(bottom - scale * x)

    x0, y0 = pixel(front, half)
    x1, y1 = pixel(-1, -half)
    d.rectangle((x0, y0, x1, y1), FIELD, LINE, width=2)
    for metre in range(-3, 8):
        gx, gy = pixel(metre, metre)
        if x0 < gx < x1:
            d.line((gx, y0 + 2, gx, y1 - 2), "#193141")
        if y0 < gy < y1:
            d.line((x0 + 2, gy, x1 - 2, gy), "#193141")
    for j, y in enumerate((left, right) if red else (right, left)):
        x, _ = pixel(front, y)
        d.line((x - width * scale / 2, y0, x + width * scale / 2, y0), ACCENTS[j], 6)
        d.circle(pixel(*pair["goal"][j, :2]), scale * 0.45, outline=ACCENTS[j], width=2)
    boxes = _cabinets(scene)
    for i, (bx, by, hx, hy, _) in enumerate(boxes):
        a, b = pixel(bx + hx, by + hy)
        c, e = pixel(bx - hx, by - hy)
        d.rounded_rectangle((a, b, c, e), 3, "#765532", GOLD, width=2)
        if len(boxes) >= 2:
            font_size = max(10, min(15, e - b - 1, c - a - 1))
            _text(d, *pixel(bx, by), "ABC"[i], font_size, INK, BOLD, "mm")
        else:
            for y in range(b + 6, e - 3, 7):
                d.line((a + 4, y, c - 4, y), "#a27a49", 1)
    for j, color in enumerate(ACCENTS):
        k = min(tick, int(pair["length"][j]))
        positions = [pixel(*state[:2]) for state in pair["state"][j, : k + 1]]
        if len(positions) > 1:
            d.line(positions, color, 4, joint="curve")
        angle = pair["state"][j, k, 8]
        x, y = positions[-1]
        points = [
            (x - 12 * math.sin(angle + a), y - 12 * math.cos(angle + a)) for a in (0, 2.45, -2.45)
        ]
        d.polygon(points, color, BG, 1)
    d.line((668, 547, 668 + scale, 547), MUTED, 2)
    for end in (668, 668 + scale):
        d.line((end, 543, end, 551), MUTED, 2)
    _text(d, 676 + round(scale), 548, "1 m", 15, MUTED)
    d.circle((814, 547), 7, outline=MUTED, width=2)
    _text(d, 828, 548, "Stop zone", 15, MUTED)


def _panel(d: ImageDraw.ImageDraw, pair: dict[str, np.ndarray], lane: int, tick: int) -> None:
    x, color = LANES[lane], ACCENTS[lane]
    length = int(pair["length"][lane])
    outcome = pair["outcome"][lane]
    ended = tick >= length
    state = pair["state"][lane, min(tick, length)]
    text = PROMPTS[int(pair["instruction"][lane])]
    d.circle((x + 24, 154), 7, color)
    title_size = 22 if _font(22, BOLD).getlength(text.capitalize()) <= 398 else 19
    _text(d, x + 43, 154, text.capitalize(), title_size, color, BOLD)
    label = DONE[outcome] if ended else "In flight"
    status = (MINT if outcome == "S" else GOLD) if ended else INK
    _text(d, x + 569, 154, label, 18, status, BOLD, "rm")
    _text(d, x + 20, 609, f"ALT   {state[2]:.2f} m", 18, INK, MONO)
    _text(d, x + 196, 609, f"SPEED   {np.linalg.norm(state[3:6]):.2f} m/s", 18, INK, MONO)
    _text(d, x + 568, 609, f"{min(tick, length) / HZ:.2f} s", 18, status, MONO, "rm")
    d.line((x + 20, 633, x + 568, 633), LINE)
    cmd = pair["action"][lane, min(tick, length - 1)]
    roll, pitch, yaw, thrust = attitude(cmd)
    for index, (horizontal, vertical, name) in enumerate(
        ((-cmd[2], cmd[3], "Yaw / thrust"), (cmd[0], cmd[1], "Roll / pitch"))
    ):
        cx, cy = x + 73 + 134 * index, 709
        d.circle((cx, cy), 52, FIELD, LINE, 2)
        d.line((cx - 50, cy, cx + 50, cy), LINE)
        d.line((cx, cy - 50, cx, cy + 50), LINE)
        d.circle((cx, cy), 25, outline=LINE)
        # A square-to-circle display leaves the numerical bar readouts unmodified.
        center = (
            cx + 43 * horizontal * math.sqrt(1 - vertical**2 / 2),
            cy - 43 * vertical * math.sqrt(1 - horizontal**2 / 2),
        )
        d.line(((cx, cy), center), color, 3)
        d.circle(center, 8, color, INK, 2)
        _text(d, cx, 786, name, 16, MUTED, "", "mm")
    _text(d, x + 292, 662, "LAST SETPOINT" if ended else "ATTITUDE COMMAND", 14, MUTED, BOLD)
    for index, (key, val, units) in enumerate(
        (("Roll", roll, "°"), ("Pitch", pitch, "°"), ("Yaw", yaw, "°"), ("Thrust", thrust, " N"))
    ):
        y = 691 + 30 * index
        _text(d, x + 292, y, key, 17, INK)
        d.line((x + 362, y, x + 462, y), FIELD, 7)
        d.line((x + 412, y, x + 412 + 50 * cmd[index], y), color, 7)
        d.line((x + 412, y - 5, x + 412, y + 5), MUTED, 1)
        value = f"{math.degrees(val):+.1f}" if index < 3 else f"{val:.3f}"
        _text(d, x + 568, y, value + units, 17, INK, MONO, "rm")


def _layout(
    scene: np.ndarray, pair_index: int, ordinal: int, count: int, family: str = ""
) -> Image.Image:
    canvas = Image.new("RGB", CANVAS, BG)
    d = ImageDraw.Draw(canvas)
    for dx in (-13, 13):
        for dy in (-13, 13):
            d.line((65, 62, 65 + dx, 62 + dy), MINT, 4)
            d.circle((65 + dx, 62 + dy), 11, BG, MINT, 3)
    d.circle((65, 62), 6, MINT)
    _text(d, 108, 62, "Aer-JEPA", 36, INK, BOLD)
    d.line((322, 32, 322, 91), LINE, 2)
    title = (
        f"{family.capitalize()}   /   Room {pair_index:03d}"
        if family
        else "Same room, same start, different instructions"
    )
    _text(d, 354, 44, title, 28, INK, BOLD)
    _text(d, 355, 82, f"RGB + onboard state   /   {HZ} Hz attitude control   /   No ToF", 19, MUTED)
    _text(d, 1564, 46, f"CASE {ordinal:02d} / {count:02d}", 21, MINT, BOLD, "rm")
    tag = "HOLDOUT" if family else f"PAIR {pair_index:04d}"
    _text(d, 1564, 80, f"CRAZYFLOW   /   {tag}", 17, MUTED, MONO, "rm")
    for x in LANES:
        d.rounded_rectangle((x, 119, x + 587, 813), 18, PANEL)
    d.rounded_rectangle((644, 119, 956, 813), 18, PANEL)
    _text(d, 800, 153, "Flight paths", 23, INK, BOLD, "mm")
    _text(d, 800, 185, "Offline overlay", 16, MUTED, "", "mm")
    d.line((668, 577, 932, 577), LINE)
    _text(d, 668, 610, "STOP PROBABILITY", 15, MUTED, BOLD)
    boxes = _cabinets(scene)
    if len(boxes) == 3:
        _text(d, 800, 756, "CABINET HEIGHTS", 14, MUTED, BOLD, "mm")
    _text(
        d,
        800,
        785 if len(boxes) == 3 else 781,
        _legend(boxes),
        17,
        GOLD if boxes else MINT,
        "",
        "mm",
    )
    _text(d, 36, 856, "Simulated flight   /   FPV re-rendered from control poses", 16, MUTED)
    return canvas


def _frames(pair: dict[str, np.ndarray], base: Image.Image, device: str) -> Iterator[Image.Image]:
    last = int(max(pair["length"]))
    size = 8 if device == "cuda" else 1
    scenes = torch.as_tensor(pair["scene"], dtype=torch.float32, device=device)
    for start in range(0, last + 1, size):
        ticks = np.arange(start, min(start + size, last + 1))
        steps = np.minimum(ticks[:, None], pair["length"][None, :])
        states = pair["state"][np.arange(2)[None, :], steps]
        rgb = (
            render(
                scenes.repeat(len(ticks), 1),
                torch.as_tensor(states, dtype=torch.float32, device=device).reshape(-1, 12),
                CAMERA[1],
                CAMERA[0],
            )
            .permute(0, 2, 3, 1)
            .contiguous()
            .cpu()
            .numpy()
        )
        for j, k in enumerate(ticks):
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            for lane, x in enumerate(LANES):
                frame.paste(Image.fromarray(rgb[2 * j + lane]), (x, 189))
                _panel(draw, pair, lane, int(k))
                prob = pair["stop"][lane, min(k, pair["length"][lane] - 1)]
                y = 649 + 55 * lane
                color = ACCENTS[lane]
                _text(draw, 668, y, ("Red", "Blue")[lane], 16, color, BOLD)
                _text(draw, 932, y, f"{prob:.0%}", 17, INK, MONO, "rm")
                draw.rounded_rectangle((668, y + 18, 932, y + 26), 4, FIELD)
                if prob >= 0.005:
                    draw.rounded_rectangle((668, y + 18, 668 + 264 * prob, y + 26), 4, color)
            _map(draw, pair, int(k))
            draw.line((586, 857, 1440, 857), LINE, 5)
            draw.line((586, 857, 586 + 854 * k / max(last, 1), 857), MINT, 5)
            _text(draw, 1564, 857, f"{k / HZ:.2f} s", 18, INK, MONO, "rm")
            yield frame


def _selected(flight: Path, pairs: list[int]) -> dict[int, dict[str, np.ndarray]]:
    """Keep only requested pairs so multiple large archives need not stay in RAM."""
    keys = ("scene", "initial", "state", "action", "goal", "stop", "length", "outcome")
    with np.load(flight, allow_pickle=False) as log:
        data = {k: log[k] for k in keys}
        # Unseen-language evaluation stores the prompt actually fed to the policy separately.
        data["instruction"] = log["command" if "command" in log else "instruction"]
    _validate(data, pairs)
    return {i: {k: v[2 * i : 2 * i + 2].copy() for k, v in data.items()} for i in pairs}


def _encode(
    flights: dict[str, Path], pairs: list[int] | dict[str, int], out: Path, device: str
) -> None:
    """Stream silent H.264 with paired flights aligned by time since launch."""
    if out.resolve() in {p.resolve() for p in flights.values()}:
        raise ValueError("Choose a separate movie output file")
    if isinstance(pairs, dict):
        plan = [(pairs[k], k) for k in flights]
        selected = {family: _selected(path, [pairs[family]]) for family, path in flights.items()}
    else:
        plan = list(product(pairs, flights))
        selected = {family: _selected(path, pairs) for family, path in flights.items()}
    count = len(plan)
    out.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(out), "w", options={"movflags": "+faststart"}) as file:
        stream = file.add_stream("libx264", rate=HZ)
        stream.width, stream.height = CANVAS
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "threads": "4"}
        for order, (index, family) in enumerate(plan, 1):
            pair = selected[family][index]
            layout = _layout(pair["scene"][0], index, order, count, family)
            for k, frame in enumerate(_frames(pair, layout, device)):
                repeat = HZ // 2 if k == 0 or k == max(pair["length"]) else 1
                rgb = av.VideoFrame.from_image(frame)
                for _ in range(repeat):
                    for packet in stream.encode(rgb):
                        file.mux(packet)
            print(
                family or "Pair",
                index,
                "outcomes",
                pair["outcome"],
                "steps",
                pair["length"],
                flush=True,
            )
        for packet in stream.encode():
            file.mux(packet)


def movie(flight: Path, pairs: list[int], out: Path, device: str) -> None:
    """Replay selected red/blue pairs from one evaluation archive."""
    _encode({"": flight}, pairs, out, device)


def failures(flights: dict[str, Path], start: int) -> dict[str, int]:
    """Choose the first incomplete pair from a declared offset, independently per layout."""
    if start < 0:
        raise ValueError("Start must be nonnegative")
    result = {}
    for family, path in flights.items():
        with np.load(path, allow_pickle=False) as log:
            bad = (log["outcome"] != "S").reshape(-1, 2).any(1)
        ids = np.flatnonzero(bad[start:])
        if len(ids) == 0:
            raise ValueError(f"No failures from room {start} for {family}")
        result[family] = int(ids[0]) + start
    return result


def suite(
    directory: Path, rooms: list[int], out: Path, device: str, first_failure: int | None = None
) -> None:
    """Show every holdout family for each requested room, keeping failed runs."""
    from aer.holdout import LAYOUTS

    flights = {layout: directory / f"jepa-{layout}-normal.npz" for layout in LAYOUTS}
    _encode(
        flights, rooms if first_failure is None else failures(flights, first_failure), out, device
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--flight", type=Path)
    source.add_argument(
        "--suite", type=Path, help="Directory of jepa-{layout}-normal.npz holdout runs"
    )
    parser.add_argument(
        "--pairs",
        "--rooms",
        nargs="+",
        type=int,
        help="Zero-based room numbers, default 0 for --suite",
    )
    parser.add_argument(
        "--first-failure",
        type=int,
        help="For each layout, show the first failed pair from this room number",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.first_failure is not None and (not args.suite or args.pairs):
        parser.error("--first-failure needs --suite and cannot be combined with --rooms")
    if args.suite:
        suite(args.suite, args.pairs or [0], args.out, args.device, args.first_failure)
    elif args.pairs:
        movie(args.flight, args.pairs, args.out, args.device)
    else:
        parser.error("--flight requires --pairs")
