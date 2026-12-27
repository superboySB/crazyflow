"""Four synchronized policy replays on a single measured Crazyflow match."""

import json

import imageio.v2 as iio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from .. import movie
from .movies import measure
from .overview import COLORS, LABELS, MAIN


def frames(folder, name, method):
    with np.load(folder / "clips" / f"{name}-{method}.npz") as f:
        trace = tuple(f[k] for k in ("x", "ball", "velocity", "events"))
        return trace, float(f["reward"])


def render(root, metadata, camera):
    case, seed, episode, name = metadata
    title = {
        "duel": "Standard defense",
        "gust": "Reversing wind",
        "shift": "Wind and varied positions",
    }[case]
    tracks = {method: frames(root, name, method) for method in MAIN}
    last = max(len(t[-1]) for t, _ in tracks.values()) - 1
    path = root / f"{name}.mp4"
    with iio.get_writer(
        path,
        fps=25,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=2,
        ffmpeg_log_level="error",
        output_params=["-movflags", "+faststart", "-threads", "3", "-crf", "19"],
    ) as writer:
        for i in [*range(3, last, 4), last]:
            frame = Image.new("RGB", (1920, 1216), movie.INK)
            pen = ImageDraw.Draw(frame)
            pen.text(
                (20, 19),
                f"CF21B    /    {title}     ·     training seed {seed}     ·     "
                f"episode {episode:03d}",
                font=movie.font(19, True),
                fill=movie.WHITE,
                anchor="lm",
            )
            pen.text(
                (1900, 19),
                "BLUE attacks    /    same serve and disturbances",
                font=movie.font(17),
                fill=movie.PALE,
                anchor="rm",
            )
            for n, (method, (trace, reward)) in enumerate(tracks.items()):
                x, y = n % 2 * 960, 40 + n // 2 * 588
                index = min(len(trace[-1]) - 1, i)
                shot = movie.render(*camera, "duel", episode, index, *trace)
                frame.paste(shot.resize((960, 540), Image.Resampling.LANCZOS), (x, y + 48))
                pen.rectangle((x, y, x + 959, y + 47), fill="#152f42")
                pen.rectangle((x, y, x + 9, y + 47), fill=COLORS[method])
                pen.text(
                    (x + 22, y + 24),
                    LABELS[method],
                    font=movie.font(24, True),
                    fill=movie.WHITE,
                    anchor="lm",
                )
                pen.text(
                    (x + 350, y + 24),
                    measure(index, *trace),
                    font=movie.font(18),
                    fill=movie.GOLD,
                    anchor="lm",
                )
                if (
                    index == len(trace[-1]) - 1
                    or np.count_nonzero(trace[-1][: index + 1, 0] == 2) > 0
                ):
                    pen.text(
                        (x + 942, y + 24),
                        f"Team score   {reward:.4f}",
                        font=movie.font(19, True),
                        fill=movie.WHITE,
                        anchor="rm",
                    )
            pen.rectangle((959, 40, 961, 1215), fill="#43647a")
            if name == "contrast" and i == last:
                frame.resize((1440, 912), Image.Resampling.LANCZOS).save(root / "replay.png")
            for _ in range(21 if i == last else 1):
                writer.append_data(np.asarray(frame))
    print(path, flush=True)


def run(args):
    root = args.output
    report = json.loads((root / "results.json").read_text())
    model = mj.MjModel.from_xml_string(movie.scene_xml())
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    with (
        mj.Renderer(model, width=movie.MAIN, height=movie.H) as renderer,
        mj.Renderer(model, width=248, height=184) as detail,
    ):
        for clip in report["clips"]:
            if args.clip is None or args.clip == clip[-1]:
                render(root, clip, (renderer, detail, model, data, cam))
