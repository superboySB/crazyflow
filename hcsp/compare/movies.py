"""Synchronized MuJoCo replays of paired independent tests, with no dynamics in the renderer."""

import json

import imageio.v2 as iio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .. import movie

NAMES = {"ma": "MA-BPTT", "mappo": "MAPPO"}
CAPTIONS = {"duel": "Standard defense", "shift": "Wind + varied positions"}


def read_clip(root, case, method):
    with np.load(root / "clips" / f"{case}-{method}.npz") as f:
        return tuple(f[k] for k in ("x", "ball", "velocity", "events"))


def measure(frame, x, ball, velocity, events):
    touches = np.flatnonzero(
        (events[:, 0] >= 0) & (events[:, 0] < 3) & (np.arange(len(events)) <= frame)
    )
    if not len(touches):
        return "Waiting for first pass"
    i = touches[-1]
    player = events[i, 0]
    b, v = ball[i], velocity[i]
    height = [2.2, 2.8, 1.7][player]
    falling = np.sqrt(max(0.01, v[2] ** 2 + 19.62 * (b[2] - height)))
    t = np.clip((v[2] + falling) / 9.81, 0.08, 2.2)
    projected = b[:2] + v[:2] * t
    offset = np.linalg.norm(projected - x[i, player + 1, :2])
    label = ["Pass gap", "Set gap", "Defender clearance"][player]
    return f"{label}     {offset:.2f} m"


def render_pair(root, metadata, case, camera):
    clips = {m: read_clip(root, case, m) for m in NAMES}
    last = max(len(clip[-1]) for clip in clips.values()) - 1
    path = root / (case + ".mp4")
    with iio.get_writer(
        path,
        fps=25,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=2,
        ffmpeg_log_level="error",
        output_params=["-movflags", "+faststart", "-threads", "3", "-crf", "19"],
    ) as writer:
        for frame in [*range(3, last, 4), last]:
            canvas = Image.new("RGB", (1920, 612), "#12293d")
            pen = ImageDraw.Draw(canvas)
            for i, (method, clip) in enumerate(clips.items()):
                idx = min(len(clip[-1]) - 1, frame)
                shot = movie.render(*camera, "duel", metadata["episode"], idx, *clip)
                left = i * 960
                canvas.paste(shot.resize((960, 540), Image.Resampling.LANCZOS), (left, 72))
                pen.text(
                    (left + 18, 35),
                    NAMES[method],
                    fill=movie.WHITE,
                    font=movie.font(27, True),
                    anchor="lm",
                )
                label = f"{CAPTIONS[case]}   /   seed {metadata['seed']}"
                pen.text((left + 203, 36), label, fill="#b6c7d9", font=movie.font(18), anchor="lm")
                pen.text(
                    (left + 940, 35),
                    measure(idx, *clip),
                    fill=movie.GOLD,
                    font=movie.font(19, True),
                    anchor="rm",
                )
            pen.rectangle((959, 0, 961, 611), fill="#42637d")
            if case == "duel" and frame == min(511, last):
                canvas.resize((1440, 459), Image.Resampling.LANCZOS).save(root / "duel.png")
            for _ in range(19 if frame == last else 1):
                writer.append_data(np.asarray(canvas))
    print(path, flush=True)


def run(args):
    root = args.output
    meta = json.loads((root / "results.json").read_text())["clip"]
    model = mj.MjModel.from_xml_string(movie.scene_xml())
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    with (
        mj.Renderer(model, width=movie.MAIN, height=movie.H) as renderer,
        mj.Renderer(model, width=248, height=184) as detail,
    ):
        for case in CAPTIONS:
            render_pair(root, meta, case, (renderer, detail, model, data, cam))
