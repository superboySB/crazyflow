"""Compose the five paired detours as a 20 fps H.264 flight review with a live plan view."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import shapely as sh
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import shape

from scale_nav.geometry import heading

ROOT = Path(__file__).resolve().parents[1]
FPS = 20
BG = "#08141F"
PANEL = "#122637"
WHITE = "#EDF7FC"
FAINT = "#A7BCCA"
GOOD = "#55E8C7"
HOT = "#FF805F"
GOLD = "#FFD384"
ASSEMBLY = (1280, 720)
FONTS = Path("/usr/share/fonts/opentype/noto")


@lru_cache(None)
def font(size, bold):
    fn = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    return ImageFont.truetype(str(FONTS / fn), size, index=2)


def label(draw, xy, text, size, color=WHITE, bold=False, anchor="lm"):
    draw.text(xy, text, font=font(size, bold), fill=color, anchor=anchor)


def disk(d, p, r, fill, edge=None, width=1):
    x, y = p
    d.ellipse((x - r, y - r, x + r, y + r), fill, edge, width)


class Plan:
    def __init__(self, clip):
        self.poses = np.array(clip["poses"])
        self.direct = np.array(clip["direct"]["poses"])
        self.end = clip["direct"]["elapsed_s"]
        self.origin = self.poses[0, :2]
        self.basis = heading(self.poses[0, 3])[[1, 0]] * [[1, 1], [-1, -1]]
        self.goal = np.array(clip["goal"])
        pts = np.vstack([self.poses[:, :2], self.goal, self.direct[:, :2]])
        uv = (pts - self.origin) @ self.basis.T
        self.scale = 337 / max(3.45, np.ptp(uv, axis=0).max() + 0.22)
        self.center = (uv.min(0) + uv.max(0)) * 0.5
        area = sh.transform(shape(clip["area"]), self.px)
        canvas = Image.new("RGB", (840, 790), "#42323A")
        d = ImageDraw.Draw(canvas)
        for i in range(-810, 870, 22):
            d.line([(i, 0), (i + 790, 790)], fill="#503D44", width=2)
        for g in sh.get_parts(area):
            d.polygon(list(g.exterior.coords), fill="#102E3A", outline="#966559", width=3)
            for h in g.interiors:
                d.polygon(list(h.coords), fill="#48343C", outline="#A97465", width=3)
        self.path = self.px(self.poses[:, :2])
        self.ghost = self.px(self.direct[:, :2])
        start = self.path[0]
        step = 2 * self.scale
        for k in range(2):
            for u in np.arange(start[k] % step, 840, step):
                for v in range(0, 840, 12):
                    p = (u, v) if k == 0 else (v, u)
                    d.point(p, fill="#83a5aa")
        # The dashed segment joins start and the actual final position, not an oracle command.
        start, end = self.path[[0, -1]]
        n = max(2, round(np.linalg.norm(end - start) / 22))
        for i in range(n):
            d.line(
                [tuple(start + (end - start) * (t / n)) for t in (i, i + 0.48)],
                fill="#99A8B0",
                width=3,
            )
        pos = self.px(self.goal)
        disk(d, pos, 17, "#4A3828", GOLD, 4)
        disk(d, pos, 6, GOLD)
        disk(d, start, 11, BG, WHITE, 4)
        d.line((32, 754, 32 + step, 754), fill=WHITE, width=4)
        label(d, (32, 726), "1 m", 24)
        self.bg = canvas

    def px(self, xy):
        return ((xy - self.origin) @ self.basis.T - self.center) * self.scale * 2 + [420, 392]

    def image(self, k):
        image = self.bg.copy()
        d = ImageDraw.Draw(image)
        sec = k / FPS
        idx = np.searchsorted([*np.arange(len(self.ghost) - 1) * 0.25, self.end], sec, side="right")
        trace = list(map(tuple, self.ghost[:idx]))
        if idx < len(self.ghost):
            frac = (sec - (idx - 1) * 0.25) / max(0.001, min(0.25, self.end - (idx - 1) * 0.25))
            trace.append(tuple(self.ghost[idx - 1] * (1 - frac) + self.ghost[idx] * frac))
        if len(trace) > 1:
            d.line(trace, fill=HOT, width=8, joint="curve")
        if sec >= self.end:
            x, y = trace[-1]
            disk(d, (x, y), 19, "#5D302D", HOT, 3)
            for r in (-1, 1):
                d.line([(x - 8, y - r * 8), (x + 8, y + r * 8)], fill=WHITE, width=4)
        else:
            disk(d, trace[-1], 9, HOT)
        if k:
            d.line(list(map(tuple, self.path[: k + 1])), fill=GOOD, width=8, joint="curve")
        p = self.path[k]
        right, front = (heading(self.poses[k, 3]) @ self.basis.T)[[1, 0]]
        if k == len(self.path) - 1:
            disk(d, p, 22, BG, GOOD, 4)
            disk(d, p, 10, GOOD)
        else:
            arrow = [
                p + 25 * front,
                p - 18 * front - 15 * right,
                p - 11 * front,
                p - 18 * front + 15 * right,
            ]
            d.polygon(list(map(tuple, arrow)), fill=WHITE, outline=BG, width=2)
        return image.resize((420, 395), Image.Resampling.LANCZOS)


def dashboard(c, number, count):
    canvas = Image.new("RGB", ASSEMBLY, BG)
    d = ImageDraw.Draw(canvas)
    label(d, (24, 29), "SCALE NAV     /     JEPA   +   ToF", 16, GOOD, True)
    label(d, (24, 73), f"{number:02d} / {count:02d}", 22, FAINT, True)
    label(d, (124, 70), c["case"]["title"], 30, WHITE, True)
    label(d, (24, 106), c["flight"]["instruction"], 16, FAINT)
    label(d, (1236, 25), c["case"]["scene"] + "   /   0.35 m   /   4 Hz", 15, FAINT, anchor="rm")
    d.rounded_rectangle((828, 126, 1256, 567), 12, PANEL)
    label(d, (848, 148), "俯视轨迹", 19, WHITE, True)
    label(d, (1235, 149), "起飞朝向 ↑    仅供回放", 14, FAINT, anchor="rm")
    d.rounded_rectangle((24, 583, 808, 696), 13, PANEL)
    label(d, (43, 620), "四向净空", 20, WHITE, True)
    label(d, (43, 651), "8 × 8   /   米", 15, FAINT)
    for j, name in enumerate("前右后左"):
        label(d, (247 + 155 * j, 618), name, 17, FAINT)
    for i, (name, color) in enumerate([("实际轨迹", GOOD), ("关闭避障", HOT), ("参考点", GOLD)]):
        x = 845 + i * 146
        if i == 2:
            disk(d, (x, 599), 6, None, color, 2)
        else:
            d.line((x - 8, 599, x + 10, 599), color, 4)
        label(d, (x + 21, 599), name, 16, color, True)
    return canvas


def frames(folder, c, number, count):
    plan = Plan(c)
    base = dashboard(c, number, count)
    poses = np.array(c["poses"])
    cm = np.array(c["tof"])
    elapsed = c["flight"]["elapsed_s"]
    dist = np.r_[0.0, np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).cumsum()]
    if len(poses) != 1 + round(FPS * elapsed):
        raise ValueError("Unexpected clip length")
    ramp = np.array(
        [
            [255, 79, 60],
            [255, 148, 68],
            [247, 203, 106],
            [82, 193, 199],
            [47, 126, 162],
            [30, 74, 110],
        ]
    )
    colors = ramp[np.searchsorted([21, 38, 62, 100, 185], cm)]
    for i, p in enumerate(poses):
        frame = base.copy()
        d = ImageDraw.Draw(frame)
        with Image.open(folder / f"{i:03d}.jpg") as fpv:
            frame.paste(fpv.resize((784, 441), Image.Resampling.LANCZOS), (24, 126))
        frame.paste(plan.image(i), (832, 168))
        t = i / FPS
        stopped = i == len(poses) - 1
        g = c["flight"]["commands"]
        active = (
            not stopped
            and np.linalg.norm(np.subtract(g[i // 5]["issued_action3"], g[i // 5]["base"])[:2])
            > 0.01
        )
        state = "已到达  ·  停车" if stopped else ("避障干预" if active else "跟踪航点")
        color = GOOD if stopped else GOLD if active else WHITE
        label(d, (840, 75), state, 21, color, True)
        label(d, (1240, 75), f"{t:.2f} / {elapsed:.2f} s", 24, WHITE, True, "rm")
        d.rounded_rectangle((837, 102, 1240, 107), 3, "#2D4858")
        if i:
            d.rounded_rectangle((837, 102, 837 + 403 * i / (len(poses) - 1), 107), 3, GOOD)
        for j in range(4):
            x = 157 + j * 155
            for z, col in enumerate(colors[i, j].reshape(64, 3)):
                a, b = x + 10 * (z % 8), 601 + 10 * (z // 8)
                d.rectangle((a, b, a + 7, b + 7), tuple(col))
            label(d, (x + 90, 654), f"{cm[i, j].min() / 100:.2f}", 20, WHITE, True)
        label(d, (832, 640), f"已飞  {dist[i]:.2f} m", 19, GOOD, True)
        label(
            d,
            (1248, 640),
            f"两端直连穿障  {c['flight']['detour']['chord_blocked_m']:.2f} m",
            16,
            FAINT,
            anchor="rm",
        )
        if t >= plan.end:
            label(d, (832, 678), f"关闭避障    {plan.end:.2f} s  碰撞", 18, HOT, True)
        else:
            label(d, (832, 678), "关闭避障    同步飞行中", 17, FAINT)
        yield frame


def write(a):
    global FONTS
    FONTS = a.fonts
    items = json.loads(a.selected.read_bytes())
    a.out.mkdir(parents=True, exist_ok=True)
    chapters = []
    gif = []
    k = 0
    with av.open(str(a.out / "detours.mp4"), "w", options={"movflags": "+faststart"}) as v:
        s = v.add_stream("libx264", rate=FPS)
        s.width, s.height = ASSEMBLY
        s.pix_fmt = "yuv420p"
        s.options = {"crf": "18", "threads": "4", "preset": "fast"}
        for j, item in enumerate(items, 1):
            folder = a.clips / item["id"]
            c = json.loads((folder / "clip.json").read_bytes())
            if c["case"]["policy"] != item["policy"] or c["flight"]["episode"] != item["id"]:
                raise ValueError("Mismatched flight clip")
            c["case"].update(item)
            chapters.append(dict(**item, start_s=k / FPS))
            n = len(c["poses"])
            print(j, item["title"], n, k / FPS, flush=True)
            for i, frame in enumerate(frames(folder, c, j, len(items))):
                if a.stills and i in [0, n // 2, n - 1]:
                    frame.save(a.out / f"frame-{j}-{i}.jpg", quality=94)
                if i % 10 == 0 or i == n - 1:
                    gif.append(frame.resize((768, 432), Image.Resampling.LANCZOS))
                for _ in range(12 if not i else 25 if i == n - 1 else 1):
                    video = av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")
                    for packet in s.encode(video):
                        v.mux(packet)
                    k += 1
        for packet in s.encode():
            v.mux(packet)
    (a.out / "chapters.json").write_text(json.dumps(chapters, ensure_ascii=False, indent=2) + "\n")
    gif[0].save(
        a.out / "detours.gif",
        save_all=True,
        append_images=gif[1:],
        duration=160,
        loop=0,
        optimize=True,
    )
    print("Movie length", k / FPS, "s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selected", type=Path, default=ROOT / "assets/detours/playlist.json")
    p.add_argument("--clips", type=Path, default=Path("/nav/runs/detours/clips"))
    p.add_argument("--out", type=Path, default=Path("/nav/runs/detours/media"))
    p.add_argument("--fonts", type=Path, default=FONTS)
    p.add_argument("--stills", action="store_true")
    write(p.parse_args())
