"""Replay measured MuJoCo poses next to the actual pre-action wrist image and tracking error."""

import argparse
import json
from pathlib import Path

import cv2
import imageio_ffmpeg as ffmpeg
import matplotlib
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS = {"peg": "peginhole_difficult_1", "cabinet": "cabinet", "valve": "rotatevalve"}
PAPER = "#f3f6f5"
INK = "#162937"
GREEN = "#047961"
ORANGE = "#b4471d"


def font(size, bold=False):
    name = "DejaVuSans-Bold" if bold else "DejaVuSans"
    return ImageFont.truetype(
        str(Path(matplotlib.get_data_path()) / "fonts/ttf" / (name + ".ttf")), size
    )


def run(a):
    root = a.run
    meta = json.loads((root / "episode_000/metrics.json").read_text())
    attempts = json.loads((root / "attempts.json").read_text())["steps"]
    trace = sorted(root.glob("attempt-*.npz"))[-1]
    with np.load(trace, allow_pickle=False) as history:
        pos, vel, reference, actual = [history[k] for k in ("qpos", "qvel", "action", "position")]
    video = cv2.VideoCapture(str(root / "episode_000/video.mp4"))
    assert len(pos) == attempts[-1] == int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    errors = np.linalg.norm(reference[:, :3] - actual, axis=-1) * 1000.0
    xml = Path("outputs/upstream/am_mujoco_ws/envs/assets") / (
        "hexa_scorpion_4dofarm_" + ASSETS[a.task] + ".xml"
    )
    model = mj.MjModel.from_xml_path(str(xml))
    model.vis.global_.offwidth = 814
    model.vis.global_.offheight = 544
    model.vis.headlight.ambient[:] = [0.55, 0.55, 0.55]
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.elevation = -15
    cam.distance = 2.28
    cam.azimuth = 69 if a.task != "cabinet" else 306
    cam.lookat[:] = [0.13, 0, 1.03]
    data = mj.MjData(model)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    writer = ffmpeg.write_frames(
        str(a.out),
        (1280, 720),
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-crf", "20", "-threads", "3", "-movflags", "+faststart"],
    )
    writer.send(None)
    big, label, small, num = font(30, True), font(19, True), font(16), font(21)
    top = max(10, np.ceil(errors.max() / 5) * 5)
    path = [
        (862 + int(377 * i / max(1, len(pos) - 1)), int(624 - 94 * min(1.0, e / top)))
        for i, e in enumerate(errors)
    ]
    # The upstream script stores the wrist image before the control step. Frame i and
    # the rendered state below both precede action i. The chart stops at step i-1.
    with mj.Renderer(model, height=544, width=814) as renderer:
        for i in range(len(pos)):
            ok, img = video.read()
            if not ok:
                raise RuntimeError(f"Missing frame {i}")
            if i % 2 and i != len(pos) - 1:
                continue
            if i == 0:
                continue
            data.qpos[:] = pos[i - 1]
            data.qvel[:] = vel[i - 1]
            mj.mj_forward(model, data)
            renderer.update_scene(data, cam)
            panel = Image.new("RGB", (1280, 720), PAPER)
            panel.paste(Image.fromarray(renderer.render()), (24, 92))
            panel.paste(Image.fromarray(cv2.resize(img, (396, 297))[:, :, ::-1]), (856, 125))
            draw = ImageDraw.Draw(panel)
            draw.text((25, 14), "UMI-on-Air    /    " + a.task.upper(), font=big, fill=INK)
            draw.text((26, 56), a.caption, font=small, fill=GREEN)
            draw.text((858, 92), "Wrist camera", font=label, fill=INK)
            draw.text((858, 450), "End-effector error", font=label, fill=INK)
            draw.text((1247, 449), f"{errors[i - 1]:.1f} mm", font=num, fill=ORANGE, anchor="ra")
            for h, txt in [(530, f"{top:.0f} mm"), (577, ""), (624, "0")]:
                draw.line((862, h, 1240, h), fill="#bfd1d7", width=1)
                draw.text((863, h - 22), txt, font=small, fill="#526d7d")
            if i > 1:
                draw.line(path[:i], fill=ORANGE, width=2)
            x, y = path[i - 1]
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=ORANGE)
            draw.text(
                (25, 658),
                f"MuJoCo   /   {i * 0.02:05.2f} s     of    {len(pos) * 0.02:.2f} s",
                font=num,
                fill=INK,
            )
            draw.text(
                (858, 658), f"Attempt {len(attempts)}    /    50 Hz control", font=num, fill=INK
            )
            draw.line((26, 698, 1250, 698), fill="#c9d7d7", width=4)
            draw.line((26, 698, 26 + int(1224 * i / len(pos)), 698), fill=GREEN, width=4)
            if i == 2 or i == len(pos) - 1:
                panel.save(a.out.with_suffix(".png"))
            writer.send(np.ascontiguousarray(panel))
    writer.close()
    video.release()
    row = dict(
        task=a.task,
        caption=a.caption,
        steps=attempts,
        success=meta["success"],
        duration=meta["episode_duration"],
        upstream_rmse=meta["avg_position_rmse"],
        mean_after_action_mm=float(errors.mean()),
    )
    a.out.with_suffix(".json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=list(ASSETS))
    parser.add_argument("run", type=Path)
    parser.add_argument("--caption", required=True)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
