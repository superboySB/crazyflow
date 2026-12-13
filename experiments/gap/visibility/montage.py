"""Make labelled contact sheets and verify the actual RGB stream by rendering each pose again."""

import argparse
import csv
import hashlib
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from zuanfeng import camera

from .collect import HERE
from .geometry import Projection

EXAMPLES = ("normal-ends", "steep-3", "normal-3", "steep-demo", "normal-demo", "steep-0")
TEXT = {
    "full": "Full gate",
    "one_end": "One end clipped",
    "both_ends": "Both ends clipped",
    "outer_corner": "Outer corner cut",
    "one_short": "One short bar",
    "long_only": "Long bars only",
    "black": "No LED pixels",
}
BG = "#101922"
CARD = "#1c2b39"
WHITE = "#f1f5fa"
MUTED = "#a9bdcb"
CYAN = "#74dedf"
GOLD = "#ffc76b"
DIM = "#9aaec3"


def label(draw, x, y, text, size=16, color=WHITE, anchor="lt"):
    draw.text((x, y), text, fill=color, font=ImageFont.load_default(size=size), anchor=anchor)


def caption(draw, x, y, w, r):
    status = r["view"]
    col = CYAN if status == "full" else DIM if status == "black" else GOLD
    draw.rectangle((x, y, x + w - 1, y + 32), fill=CARD)
    draw.rectangle((x, y, x + 3, y + 32), fill=col)
    label(draw, x + 11, y + 9, TEXT[status], 15, col)
    label(
        draw, x + w - 9, y + 9, f"{float(r['camera_to_plane_m']) * 1000:+.1f} mm", 14, MUTED, "rt"
    )


def full(path, frames, rows):
    w, h = 224, 168
    dx, dy = w + 10, h + 70
    im = Image.new("RGB", (8 * dx + 38, 4 * dy + 120), BG)
    d = ImageDraw.Draw(im)
    r = rows[0]
    title = (
        f"Flight {r['seed']} / {r['index']}     |     "
        f"Gate {float(r['gate_deg']):+.2f} deg     |     "
        f"Expert {r['expert']}     |     {'Success' if r['success'] == '1' else 'Collision'}"
    )
    label(d, 24, 21, title, 28)
    label(
        d,
        24,
        62,
        "MuJoCo RGB     640 x 480     /     25 Hz     /     32 of 32 frames received     /     "
        "Signed camera distance to gate plane in mm",
        17,
        MUTED,
    )
    for i, (frame, row) in enumerate(zip(frames, rows, strict=True)):
        x, y = 24 + (i % 8) * dx, 104 + (i // 8) * dy
        label(d, x + 2, y, f"{i:02d}     {float(row['time_s']):.2f} s", 15)
        label(d, x + w - 3, y, row["phase"], 14, MUTED, "rt")
        im.paste(Image.fromarray(frame).resize((w, h), Image.Resampling.LANCZOS), (x, y + 22))
        caption(d, x, y + h + 22, w, row)
    im.save(path, optimize=True)


def compare(path, records):
    width, height = 320, 240
    dx, dy = width + 10, height + 47
    im = Image.new("RGB", (4 * dx + 224, 4 * dy + 176), BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 21, "What the camera sees at the gate", 33)
    label(
        d,
        24,
        68,
        "Four successful flights  /  25 Hz  /  Every RGB frame received  /  "
        "Positive distance means the camera has yet to cross the plane.",
        17,
        MUTED,
    )
    for j in range(4):
        x = 210 + j * dx
        label(d, x, 112, f"Frame {13 + j}      {(13 + j) * 0.04:.2f} s", 20)
    for i, name in enumerate(EXAMPLES[:4]):
        frames, rows = records[name]
        r = rows[0]
        y = 145 + i * dy
        label(d, 23, y + 34, "GATE TILT", 14, MUTED)
        label(d, 23, y + 61, f"{float(r['gate_deg']):+.2f} deg", 25)
        label(d, 23, y + 117, "SEED / INDEX", 14, MUTED)
        label(d, 23, y + 140, f"{r['seed']} / {r['index']}", 18)
        label(d, 23, y + 191, f"Expert {r['expert']}", 15, CYAN)
        for j in range(4):
            x = 210 + j * dx
            im.paste(
                Image.fromarray(frames[j + 13]).resize((width, height), Image.Resampling.LANCZOS),
                (x, y),
            )
            caption(d, x, y + height, width, rows[j + 13])
    im.save(path, optimize=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=HERE / ".work")
    p.add_argument("--out", type=Path, default=HERE / "evidence")
    a = p.parse_args()
    records = {}
    for name in EXAMPLES:
        with (a.out / f"{name}.csv").open() as src:
            rows = list(csv.DictReader(src))
        r = rows[0]
        band = r["band"]
        suffix = "demo" if "demo" in name else r["seed"]
        j = int(r["index"])
        with np.load(a.work / f"{band}-{suffix}.npz") as source:
            states = source["state"][:, j]
            roll = source["roll"][j]
            proj = Projection(source["half"][j])
        frames = []
        with mujoco.Renderer(proj.m, 480, 640) as renderer:
            for i, row in enumerate(rows):
                frame = camera.camera_frame(renderer, proj.d, states[i, :7], roll)
                assert hashlib.blake2b(frame, digest_size=8).hexdigest() == row["frame_blake2b_64"]
                assert np.count_nonzero(frame[..., 2]) == int(row["lit_pixels"])
                cams = renderer.scene.camera
                origin = (cams[0].pos + cams[1].pos) * 0.5
                np.testing.assert_allclose(origin, proj.d.cam_xpos[0], atol=5e-7)
                np.testing.assert_allclose(float(row["camera_to_plane_m"]), -origin[0], atol=5e-7)
                frames.append(frame)
        records[name] = frames, rows
        full(a.out / f"{name}.png", frames, rows)
        np.savez_compressed(a.out / f"{name}.npz", rgb=np.stack(frames))
        print(name, len(frames), "RGB hashes matched")
    compare(a.out / "comparison.png", records)


if __name__ == "__main__":
    main()
