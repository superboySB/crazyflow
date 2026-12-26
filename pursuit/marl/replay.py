"""Aligned simulator rollouts with MuJoCo cameras, rendered at real time."""

import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from pursuit import evaluate, learning, task, video

from . import common as c
from . import real, report, world


def draw_side(m, data, renderer, trajectory, i, label, x, color, frame):
    scores, pos, quat, prey, oc = trajectory
    view = video.arena_view(m, data, renderer, pos, quat, oc, i)
    frame.paste(Image.fromarray(view), (x, 72))
    pen = ImageDraw.Draw(frame)
    capture = np.flatnonzero(scores.capture[: i + 1])
    status = f"First capture   {(1 + capture[0]) / 100:.2f} s" if len(capture) else "Searching"
    if i == 799 and not len(capture):
        status = "Timeout"
    bad = (scores.wall + scores.pair + scores.cylinder > 0) | scores.ground
    violations = bad[: i + 1].sum()
    pen.text((x + 22, 19), label, font=video.font(26, True), fill=color)
    pen.text((x + 349, 23), status, font=video.font(19, True), fill=video.TEXT)
    pen.text(
        (x + 20, 668),
        f"Time in range  {scores.capture[: i + 1].sum() / 100:.2f} s",
        font=video.font(17),
        fill=video.TEXT,
    )
    pen.text(
        (x + 376, 668),
        f"Violation ticks  {violations:3d}",
        font=video.font(17),
        fill="#FFA380" if violations else "#92DFCB",
    )
    pen.rectangle((x + 20, 701, x + 620, 705), fill="#43546B")
    pen.rectangle((x + 20, 701, x + 20 + 600 * (i + 1) / 800, 705), fill=color)


def pair(path, label, trajectories, cyl, preview):
    m = video.model(cyl)
    data = mj.MjData(m)
    thumbnails = []
    print(
        path,
        [int(np.argmax(x[0].capture) + 1) if x[0].capture.any() else None for x in trajectories],
    )
    with mj.Renderer(m, height=576, width=640) as renderer, video.encoder(path) as encoder:
        for i in range(3, 800, 4):
            frame = Image.new("RGB", (1280, 720), "#101A28")
            for j, trajectory in enumerate(trajectories):
                draw_side(
                    m,
                    data,
                    renderer,
                    trajectory,
                    i,
                    report.LABELS[j],
                    640 * j,
                    ("#FFB078", "#75E5D6")[j],
                    frame,
                )
            pen = ImageDraw.Draw(frame)
            pen.line((640, 72, 640, 648), fill="#40526B", width=2)
            pen.text((20, 91), label, font=video.font(17), fill=video.SUB)
            pen.text(
                (1060, 91), f"{(i + 1) / 100:.2f} / 8.00 s", font=video.font(17), fill=video.SUB
            )
            encoder.write(frame.tobytes())
            if preview and (i - 3) % 16 == 0:
                thumbnails.append(frame.resize((800, 450), Image.Resampling.LANCZOS))
    if thumbnails:
        thumbnails[0].save(
            path.with_suffix(".gif"),
            save_all=True,
            append_images=thumbnails[1:],
            duration=160,
            loop=0,
        )


def record(args, cfg):
    seed = cfg["seeds"][0]
    low, meta = learning.read(world.LOW)
    n = report.N
    noise = jnp.zeros((c.H, n, 3, 3))

    @jax.jit
    def fly(net, scene):
        return real.episode(low, meta["tables"], net, scene, noise, "video")[1]

    args.output.mkdir(exist_ok=True, parents=True)
    for suite, layout in (("stress", "wall"), ("stress", "narrow_gap"), ("grid", "random")):
        scene = evaluate.conditions(suite, report.SEED, n)
        idx = task.SCENES.index(layout)
        tracks = []
        for method in report.METHODS[:2]:
            actor = c.read(args.root / method / str(seed) / "best.npz")
            out = fly(actor, scene)
            scores, pos, quat, vel, q, oc = jax.device_get(jax.tree.map(lambda x: x[:, idx], out))
            tracks.append((scores, np.concatenate([pos, q], axis=1), quat, q, oc))
        label = f"{suite}  /  {layout}".upper()
        pair(
            args.output / f"{suite}-{layout}.mp4",
            label,
            tracks,
            np.asarray(scene.cylinders[idx]),
            preview=layout == "wall",
        )
