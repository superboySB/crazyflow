"""Compose paired presentations from two original Matplotlib GUI renders."""

import json
import tempfile
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from . import guard
from . import runtime as rt
from .diagnose import audit
from .learn import restore

INK = "#153247"
SOFT = "#476579"
OK = "#087069"
BAD = "#b0382e"
LINK = "#2a5c9f"
SIZE = (1344, 832)


@lru_cache
def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(
        str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / filename), size
    )


def label(draw, x, y, words, color=INK, size=17, bold=False, anchor="lm"):
    draw.text((x, y), words, font=font(size, bold), fill=color, anchor=anchor)


def annotate(path):
    state = path.graph.env_states
    obj = state.object[:, 0]
    target = state.goal[:, 0]
    error = obj[:, :2] - target[:, :2]
    phi = obj[:, 4] - target[:, 2]
    n = int(state.real_num_agents[0])
    return dict(
        drones=state.agent[:, :n, :2],
        obstacles=np.concatenate(
            (state.obstacle.center[0], state.obstacle.radius[0, :, None]), axis=-1
        ),
        yaw_actual=obj[:, 4],
        yaw_goal=float(target[0, 2]),
        position=obj[:, :2],
        target=target[0, :2],
        distance=np.linalg.norm(error, axis=-1),
        yaw=np.abs(np.rad2deg(np.arctan2(np.sin(phi), np.cos(phi)))),
        cost=path.costs.max(axis=1),
        agents=int(state.real_num_agents[0]),
        stiffness=float(state.stiffness[0]),
    )


def make_panel(frame, i, trace, title, color, limit):
    """Center the original axes at their true aspect ratio and add live telemetry below."""
    canvas = Image.new("RGB", (638, 700), "white")
    drawing = ImageDraw.Draw(canvas)
    label(drawing, 24, 27, title, color, 20, True)
    events = trace["cost"][: i + 1].max(axis=0) >= 0
    alert = events.any()
    if alert:
        names = ("pair", "obstacle", "payload", "stretch")
        status = "Violation  /  " + ", ".join(s for s, f in zip(names, events) if f)
    elif trace["distance"][: i + 1].min() <= 0.10:
        status = "Reached  /  safe so far"
    else:
        status = "In transit  /  safe so far"
    label(drawing, 615, 27, status, BAD if alert else OK, 16, True, "rm")
    # The official renderer uses a square 10-inch figure with default Matplotlib axes.
    # Keep all axes contents, omit the debug strip, ticks and outer canvas.
    w, h = frame.size
    cut = frame.crop(
        (round(0.124 * w), round(0.119 * h), round(0.902 * w), round(0.897 * h))
    )
    canvas.paste(cut.resize((515, 515), Image.Resampling.LANCZOS), (62, 53))

    def pixel(position):
        # Map the original [-0.09,3.09] axes inside the cropped figure.
        x, y = (position + 0.09) / 3.18
        return 62 + round((0.0035 + 0.77 * x) * 515 / 0.778), 53 + round(
            (0.771 - 0.77 * y) * 515 / 0.778
        )

    trail = ImageDraw.Draw(canvas, "RGBA")
    if i > 0:
        trail.line(
            [pixel(p) for p in trace["position"][: i + 1]], fill=color + "8a", width=2
        )
    tx, ty = pixel(trace["target"])
    for a in range(0, 360, 60):
        trail.arc((tx - 16, ty - 16, tx + 16, ty + 16), a, a + 42, fill=OK, width=2)
    tx, ty = pixel(trace["position"][i])
    trail.ellipse((tx - 3, ty - 3, tx + 3, ty + 3), fill=color, outline="white")
    label(drawing, 23, 594, "Distance", SOFT)
    label(drawing, 109, 594, f"{trace['distance'][i] * 100:5.1f} cm", INK, 18, True)
    label(drawing, 238, 594, "Yaw error", SOFT)
    label(drawing, 333, 594, f"{trace['yaw'][i]:.1f}°", INK, 18, True)
    label(drawing, 447, 594, "Max cost", SOFT)
    label(
        drawing,
        612,
        594,
        f"{trace['cost'][: i + 1].max():+.2f}",
        BAD if alert else OK,
        18,
        True,
        "rm",
    )
    drawing.rounded_rectangle((20, 618, 618, 686), radius=8, fill="#edf4f6")

    def to_y(d):
        return 678 - round(52 * min(float(d) / limit, 1.0))

    for y in [to_y(0.10)]:
        drawing.line((32, y, 601, y), fill="#7db6a3", width=2)
    coords = [
        (32 + round(569 * k / 255), to_y(d))
        for k, d in enumerate(trace["distance"][: i + 1])
    ]
    drawing.line(coords, fill=color, width=3)
    x, y = coords[-1]
    drawing.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
    return canvas


def compose(output, paths, records, title, episode, labels, make_preview):
    readers = [
        ffmpeg.read_frames(str(p), pix_fmt="rgb24", input_params=["-threads", "2"])
        for p in paths
    ]
    metadata = [next(reader) for reader in readers]
    encoder = ffmpeg.write_frames(
        str(output),
        SIZE,
        fps=30,
        codec="libx264",
        pix_fmt_in="rgb24",
        quality=8,
        output_params=["-threads", "3", "-preset", "fast", "-movflags", "+faststart"],
    )
    encoder.send(None)
    limit = max(float(r["distance"].max()) for r in records)
    trace = records[0]
    header = f"{trace['agents']} drones   /   {title}   /   stiffness {trace['stiffness']:.2f}"
    preview = []
    try:
        for i, pair in enumerate(zip(*readers, strict=True)):
            canvas = Image.new("RGB", SIZE, "#e3edef")
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((0, 0, 1344, 65), fill=INK)
            label(draw, 26, 32, header, "white", 23, True)
            label(
                draw,
                1316,
                32,
                f"World {episode:03d}      Frame {i + 1:03d} / 256",
                "#e2f1f1",
                20,
                False,
                "rm",
            )
            for side, image in enumerate(pair):
                frame = Image.frombytes("RGB", metadata[side]["size"], image)
                panel = make_panel(
                    frame,
                    i,
                    records[side],
                    labels[side],
                    LINK if side == 0 else OK,
                    limit,
                )
                canvas.paste(panel, (24 + side * 658, 81))
            label(draw, 25, 806, "MRTRANSPORT    /    DGPPO", INK, 15, True)
            label(
                draw,
                1316,
                806,
                "Target ring and distance threshold   /   10 cm       ·       30 fps",
                SOFT,
                16,
                False,
                "rm",
            )
            encoder.send(canvas.tobytes())
            if make_preview and i % 5 == 0:
                preview.append(
                    canvas.resize((840, 520), Image.Resampling.LANCZOS).quantize(160)
                )
        if i != 255:
            raise ValueError("Incomplete GUI render")
    finally:
        encoder.close()
        for reader in readers:
            reader.close()
    if preview:
        preview[0].save(
            output.with_suffix(".gif"),
            save_all=True,
            append_images=preview[1:],
            loop=0,
            duration=90,
            disposal=1,
        )


def replay(env, algo, actor, gains, key, video_path):
    def run(params, random):
        return rt.test_rollout(
            env, guard.policy(algo, params, gains), algo.init_rnn_state, random
        )

    path = jax.jit(run)(actor, key)
    stats = rt.measurements(path)
    stats.update(audit(path, env, stats))
    sample = {k: v.item() for k, v in jax.device_get(stats).items()}
    path = jax.device_get(path)
    unsafe = (path.costs >= 0).any(axis=-1)
    env.render_video(path, video_path, unsafe, {}, dpi=80)
    plt.close("all")
    return sample, annotate(path)


def pack(trace):
    """Save quantized positions with original cost events, for local playback."""
    return dict(
        drone=trace["drones"].round(5).astype(float).round(5).tolist(),
        center=trace["position"].astype(float).round(5).tolist(),
        theta=trace["yaw_actual"].astype(float).round(5).tolist(),
        distance=trace["distance"].astype(float).round(6).tolist(),
        yaw=trace["yaw"].astype(float).round(3).tolist(),
        cost=trace["cost"].astype(float).round(5).tolist(),
    )


def video(args):
    manifest = yaml.safe_load(args.manifest.read_text())
    args.output.mkdir(exist_ok=True, parents=True)
    report = {}
    pages = []
    for name in args.cases or manifest:
        cfg = manifest[name]
        env = rt.environment(cfg["scenario"])
        algo = rt.controller(env)
        original = algo.params["policy"]
        checkpoint = args.root / args.group / str(args.seed) / "best.npz"
        step, _ = restore(checkpoint, algo)
        trained = algo.params["policy"]
        guard_case = cfg.get("guard", False)
        test_seed = guard.TEST if guard_case else rt.TEST
        episode = cfg["episode"]
        key = rt.keys(test_seed, 1000)[episode]
        gains = None
        labels = ["Published", "Fine-tuned"]
        if guard_case:
            choice = json.loads((args.root / "tuning" / "guard.json").read_text())
            gains = jnp.array(choice["gains"], dtype=jnp.float32)
            labels = ["Fine-tuned", "With feedback"]
        with tempfile.TemporaryDirectory() as tmp:
            left = Path(tmp) / "left.mp4"
            right = args.output / f"{name}-gui.mp4"
            before, a = replay(
                env, algo, trained if guard_case else original, None, key, left
            )
            after, b = replay(env, algo, trained, gains, key, right)
            np.testing.assert_allclose(a["position"][0], b["position"][0], atol=1e-6)
            np.testing.assert_allclose(a["target"], b["target"], atol=1e-6)
            report[name] = dict(
                seed=args.seed,
                group=args.group,
                step=step,
                test_seed=test_seed,
                before=before,
                after=after,
                **cfg,
            )
            pages.append(
                dict(
                    name=name,
                    scene=cfg["scenario"],
                    episode=episode,
                    guard=guard_case,
                    k=a["stiffness"],
                    goal=[*a["target"].tolist(), a["yaw_goal"]],
                    obstacles=a["obstacles"].tolist(),
                    left=pack(a),
                    right=pack(b),
                )
            )
            compose(
                args.output / f"{name}.mp4",
                [left, right],
                [a, b],
                cfg["title"],
                episode,
                labels,
                cfg.get("preview", False),
            )
            print(
                name,
                episode,
                "delivered",
                before["delivered"],
                after["delivered"],
                flush=True,
            )
    template = Path(__file__).with_name("viewer.html").read_text()
    data = json.dumps(
        pages, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", r"\u003c")
    (args.output / "explorer.html").write_text(template.replace("/*EPISODES*/", data))
    (args.output / "videos.json").write_text(json.dumps(report, indent=2) + "\n")
