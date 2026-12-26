"""Telemetry overlays for the two CF21B flight cameras. All positions are panel-local."""

from __future__ import annotations

import math
from bisect import bisect_right
from functools import cache, lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#07121D"
CARD = "#112436"
MUTED = "#A8BECE"
TEXT = "#F6FAFC"
GOLD = "#FFCE75"
LINE = "#365169"
END = {"model_stop": "误停", "collision": "碰撞", "max_steps": "拍数上限", "turn_limit": "轮次上限"}
VIEW = (920, 518)
MOVES = (
    "停止",
    "左转 60° 前进",
    "左转 36° 前进",
    "左转 18° 前进",
    "直行",
    "右转 18° 前进",
    "右转 36° 前进",
    "右转 60° 前进",
    "原地左转 60°",
    "原地右转 60°",
)


@cache
def _font(size: int, bold: bool, han: bool) -> ImageFont.FreeTypeFont:
    if han:
        name = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
        for directory in ("/usr/share/fonts/opentype/noto", "/nav/cache"):
            file = Path(directory) / name
            if file.exists():
                return ImageFont.truetype(str(file), size, index=2)
        raise FileNotFoundError("Install fonts-noto-cjk for the Chinese instruments.")

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    file = Path("/usr/share/fonts/truetype/dejavu") / name
    if file.exists():
        return ImageFont.truetype(str(file), size)
    try:
        from matplotlib import get_data_path
    except ImportError:
        return _font(size, bold, True)

    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


@lru_cache(maxsize=8192)
def _glyph(text: str, size: int, bold: bool, width: int) -> Image.Image:
    han = any(ord(c) > 0x2E80 for c in text)
    font = _font(size, bold, han)
    while size > 11 and font.getlength(text) > width:
        size -= 1
        font = _font(size, bold, han)
    x, y, r, b = font.getbbox(text)
    mask = Image.new("L", (max(1, r - x), max(1, b - y)))
    ImageDraw.Draw(mask).text((-x, -y), text, font=font, fill=255)
    return mask


def label(
    d: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    size: int,
    color: str = TEXT,
    bold: bool = False,
    anchor: str = "lm",
    width: int = 1920,
) -> None:
    """Use an optical centre for vertically aligned mixed-language readouts."""
    mask = _glyph(text, size, bold, width)
    left = round(x - {"l": 0, "m": 0.5, "r": 1}[anchor[0]] * mask.width)
    d.bitmap((left, round(y - mask.height / 2)), mask, fill=color)


@cache
def _veil() -> Image.Image:
    gradient = Image.new("RGBA", VIEW)
    d = ImageDraw.Draw(gradient)
    for y in range(VIEW[1]):
        alpha = max(0, 1 - y / 117, (y - 325) / 153)
        d.line((0, y, 919, y), fill=(3, 13, 24, round(192 * min(1, alpha))))
    for x in (105, 815):
        d.ellipse(
            (x - 63, 343, x + 63, 469), fill=(4, 20, 32, 202), outline=(198, 234, 244, 190), width=2
        )
    d.rounded_rectangle((205, 319, 715, 500), radius=14, fill=(5, 19, 31, 213))
    return gradient


def _stick(d: ImageDraw.ImageDraw, x: int, sx: float, sy: float, color: str, caption: str) -> None:
    y = 406
    for a in range(0, 360, 15):
        u, v = math.cos(math.radians(a)), math.sin(math.radians(a))
        r = 53 if a % 45 == 0 else 57
        d.line((x + r * u, y + r * v, x + 60 * u, y + 60 * v), MUTED, 2)
    d.rectangle((x - 36, y - 36, x + 36, y + 36), outline="#526C7D", width=1)
    for o in (-18, 0, 18):
        shade = "#7595A5" if not o else "#294A60"
        d.line((x - 36, y + o, x + 36, y + o), shade, 1)
        d.line((x + o, y - 36, x + o, y + 36), shade, 1)
    px = x + 36 * min(1, max(-1, sx))
    py = y - 36 * min(1, max(-1, sy))
    d.line((x, y, px, py), color, 4)
    d.ellipse((px - 11, py - 11, px + 11, py + 11), fill=INK, outline=color, width=3)
    d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=color)
    label(d, x, 491, caption, 20, TEXT, True, "mm")


def _horizon(d: ImageDraw.ImageDraw, roll: float, pitch: float, tint: str) -> None:
    # In x-forward, y-left, z-up coordinates a positive pitch lowers the nose.
    # An actual right bank rotates the displayed horizon counterclockwise.
    x, y = 460, 224
    r = math.radians(roll)
    c, s = math.cos(r), math.sin(r)

    def rotate(u: float, v: float) -> tuple:
        return x + c * u + s * v, y - s * u + c * v

    def stroke(points: list, hue: str, weight: int = 2) -> None:
        d.line(points, INK, weight + 2)
        d.line(points, hue, weight)

    for b in range(-30, 31, 5):
        a = math.radians(b)
        rad = 125 if b % 15 == 0 else 131
        stroke(
            [
                (x + rad * math.sin(a), y - rad * math.cos(a)),
                (x + 138 * math.sin(a), y - 138 * math.cos(a)),
            ],
            TEXT,
        )
    d.polygon([rotate(0, -126), rotate(-7, -114), rotate(7, -114)], fill=tint, outline=INK)
    for deg in range(-30, 31, 5):
        v = (deg - pitch) * 5
        if abs(v) > 92:
            continue
        extent = 105 if deg == 0 else 53 if deg % 10 else 70
        for sign in (-1, 1):
            stroke(
                [rotate(sign * 27, v), rotate(sign * extent, v)],
                tint if not deg else TEXT,
                3 if not deg else 1,
            )
        if deg and deg % 10 == 0:
            bx, by = rotate(93, v)
            d.rounded_rectangle((bx - 18, by - 10, bx + 18, by + 10), radius=4, fill=INK)
            label(d, round(bx), round(by), f"{deg:+d}", 13, TEXT, True, "mm")
    stroke([(x - 22, y), (x - 9, y), (x, y + 7), (x + 9, y), (x + 22, y)], GOLD, 3)


def _instruments(
    d: ImageDraw.ImageDraw, z: list, cmd: dict | None, hover: float, color: str, end: bool
) -> None:
    _horizon(d, z[4], z[5], color)
    if not cmd:
        for x in (105, 815):
            label(d, x, 406, "—", 25, MUTED, True, "mm")
        label(d, 460, 406, "起点即停   /   未下发飞控指令", 23, TEXT, True, "mm")
        return
    fwd, right, cw = cmd["issued_action3"]
    yaw = math.degrees(cw)
    _stick(d, 105, cw / 0.26, (z[3] / hover - 1) / 0.25, color, "偏航率  /  推力")
    _stick(d, 815, z[0] / 30, z[1] / 30, color, "横滚  /  俯仰")
    label(d, 226, 391, "末次指令" if end else "运动指令", 18, color, True)
    for i, (name, value) in enumerate(
        (
            ("前移", f"{100 * fwd:+.1f} cm"),
            ("右移", f"{100 * right:+.1f} cm"),
            ("顺偏", f"{yaw:+.1f}°"),
        )
    ):
        x = 373 + i * 130
        label(d, x, 391, name, 17, MUTED, False, "mm")
        label(d, x, 425, value, 21, TEXT, True, "mm", 125)
    label(d, 226, 425, "周期 250 ms", 15, MUTED)
    d.line((226, 450, 694, 450), LINE, 1)
    label(d, 226, 475, "右转率", 17, MUTED)
    label(d, 300, 475, f"{yaw * 4:+.1f}°/s", 19, TEXT, True)
    label(d, 473, 475, "推力偏差", 17, MUTED)
    label(d, 685, 475, f"{(z[3] / hover - 1) * 100:+.1f}%", 19, TEXT, True, "rm")


def _readouts(
    d: ImageDraw.ImageDraw,
    z: list,
    color: str,
    latency: float | None,
    batch: int,
    clearance: list,
    step: int,
    total: int,
) -> None:
    # 326 px at left are reserved for the shared-scale route map.
    d.rectangle((338, 590, 634, 811), CARD)
    label(d, 354, 617, "姿态", 20, TEXT, True)
    label(d, 506, 617, "设定", 18, color, True, "rm")
    label(d, 618, 617, "实际", 18, TEXT, True, "rm")
    d.line((354, 640, 618, 640), LINE, 1)
    for i, tag in enumerate(("横滚", "俯仰", "偏航", "推力")):
        y = 664 + 40 * i
        label(d, 354, y, tag, 19, MUTED)
        for x, v, tint in ((506, z[i], color), (618, z[4 + i], TEXT)):
            formatted = f"{v:+.1f}°" if i != 3 else f"{v:.3f} N"
            if total == 0 and x == 506:
                formatted = "—"
            label(d, x, y, formatted, 19, tint, True, "rm", 102)
    d.rectangle((646, 590, 919, 811), CARD)
    label(d, 663, 617, "电机转速", 19, TEXT, True)
    label(d, 901, 617, "RPM", 17, MUTED, True, "rm")
    for i, value in enumerate(z[17:21]):
        y = 661 + 39 * i
        label(d, 663, y, f"M{i + 1}", 17, MUTED, True)
        d.rounded_rectangle((703, y - 4, 804, y + 4), 4, fill=LINE)
        d.rounded_rectangle(
            (703, y - 4, 703 + min(101, round(101 * value / 25_000)), y + 4), 4, fill=color
        )
        label(d, 901, y, f"{value:.0f}", 20, TEXT, True, "rm")
    d.rectangle((0, 824, 919, 945), CARD)
    for i, (name, values, formatting) in enumerate(
        [
            ("位置 XYZ · m", z[8:11], "+.3f"),
            ("速度 XYZ · m/s", z[11:14], "+.2f"),
            ("角速度 pqr · °/s", z[14:17], "+.1f"),
        ]
    ):
        y = 848 + 36 * i
        label(d, 15, y, name, 17, MUTED)
        for j, value in enumerate(values):
            label(d, 236 + j * 94, y, format(value, formatting), 18, TEXT, True, "rm", 87)
    d.line((447, 838, 447, 933), LINE, 2)
    label(d, 469, 848, "飞控进度", 17, MUTED)
    label(d, 900, 848, f"{step} / {total} 拍" if total else "未下发", 19, color, True, "rm")
    label(d, 469, 884, "拍首净空 F/R/B/L" if step < total else "净空 F/R/B/L", 16, MUTED)
    label(d, 900, 884, "  ".join(f"{m:.2f}" for m in clearance) + " m", 18, TEXT, True, "rm", 290)
    label(d, 469, 920, f"决策耗时  /  整批 {batch} 条", 17, MUTED)
    label(d, 900, 920, "—" if latency is None else f"{latency:.1f} ms", 18, TEXT, True, "rm")


def panel(
    camera: Image.Image, plan: Image.Image, side: dict, k: int, name: str, color: str, hover: float
) -> Image.Image:
    """Align the displayed action with its 250 ms hold, including truncated contacts."""
    z = side["instruments"][k]
    t = side["time"][k]
    end = k == len(side["time"]) - 1
    total = len(side["actions"])
    phase = total if end else int(t * 4)
    cmd = side["actions"][min(phase, total - 1)] if total else None
    turns = side["turns"]
    index = bisect_right(turns, phase, key=lambda turn: turn["start"]) - 1
    turn = turns[index]
    code = turn["code"]
    span = (turns[index + 1]["start"] if index + 1 < len(turns) else total) - turn["start"]
    tick = min(span, phase - turn["start"] + 1)
    probability = turn.get("stop_prob")
    surface = Image.new("RGB", (920, 946), INK)
    d = ImageDraw.Draw(surface)
    d.rectangle((0, 0, 919, 55), CARD)
    d.rectangle((0, 0, 6, 55), color)
    label(d, 22, 28, name, 26, color, True, width=166)
    status = "飞行中"
    tint = TEXT
    if end:
        status, tint = (
            ("到达", "#91F4B6") if side["success"] else (END[side["termination"]], "#FF9580")
        )
    label(d, 315, 28, status, 21, tint, True, "rm")
    label(d, 379, 28, "STOP", 17, MUTED, True)
    d.rounded_rectangle((447, 23, 568, 33), 5, fill=LINE)
    if probability is not None:
        d.rounded_rectangle(
            (447, 23, 447 + round(121 * probability), 33), 5, fill=GOLD if not code else color
        )
    # The winning motion is a ten-way choice. There is no 50% STOP threshold.
    prob = "—" if probability is None else f"{probability:.3f}"
    label(d, 670, 28, prob, 21, TEXT, True, "rm")
    label(d, 897, 28, f"{t:.3f} s", 23, TEXT, True, "rm")
    view = camera.resize(VIEW, Image.Resampling.LANCZOS)
    view.paste(_veil(), mask=_veil())
    draw = ImageDraw.Draw(view)
    for x, caption, value, anchor in (
        (22, "高度", f"{z[10]:.3f} m", "lm"),
        (231, "速度", f"{math.hypot(*z[11:14]):.2f} m/s", "lm"),
        (688, "已飞", f"{side['travel'][k]:.2f} m", "rm"),
        (898, "距目标", f"{side['distance'][k]:.2f} m", "rm"),
    ):
        label(draw, x, 23, caption, 17, TEXT, True, anchor)
        label(draw, x, 55, value, 22, GOLD if x == 898 else TEXT, True, anchor)
    label(
        draw,
        225,
        344,
        "规则停车" if code != turn.get("selected", code) else f"{code}   {MOVES[code]}",
        22,
        color if code else GOLD,
        True,
        width=230,
    )
    counter = f"{tick}/{span} 拍" if span else "0 拍"
    label(draw, 695, 344, f"{index + 1}/{len(turns)} 轮    {counter}", 18, TEXT, True, "rm")
    draw.line((225, 366, 695, 366), LINE, 1)
    _instruments(draw, z, cmd, hover, color, end)
    surface.paste(view, (0, 56))
    d.rectangle((0, 574, 919 if end else round(919 * k / (len(side["time"]) - 1)), 577), color)
    surface.paste(plan, (0, 590))
    _readouts(
        d,
        z,
        color,
        turn.get("latency_ms"),
        turn["batch"],
        side["clearance"][phase],
        min(phase + 1, total),
        total,
    )
    return surface
