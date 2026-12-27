"""Four synchronized MuJoCo views. Every curve and event comes from Crazyflow."""

import json

import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from pursuit import learning, task, video

from . import common as c
from . import real, world
from .extended import LABELS, METHODS, TEST_KEY, N, scenes

CASES = (("stress", "wall"), ("rotated", "passage"), ("grid", "random"), ("mixed", "narrow_gap"))
PALETTE = ("#FFAE82", "#8EC9FF", "#E5A7FF", "#5DE0CD")
GREEN = "#6BDEAA"
RED = "#FF8B73"
GUIDE = "#2A4359"


def track_data(episode):
    scores, pos, quat, _, target, blocked = episode
    track = np.concatenate((pos, target), axis=1)
    distances = np.linalg.norm(pos - target, axis=-1)
    d = np.min(np.where(blocked, np.inf, distances), axis=1)
    bad = ((scores.wall + scores.pair + scores.cylinder) > 0) | scores.ground
    first = int(scores.capture.argmax() + 1) if np.any(scores.capture) else None
    return dict(
        track=track,
        quat=quat,
        blocked=blocked,
        distance=d,
        bad=bad,
        first=first,
        catch=scores.capture,
    )


def plot(pen, x, y, i, k, run):
    def put(dx, dy, label, size, color=video.TEXT, bold=False):
        pen.text((x + dx, y + dy), label, fill=color, font=video.font(size, bold))

    put(0, 12, LABELS[k], 24, PALETTE[k], True)
    first = run["first"]
    found = first is not None and first <= i + 1
    event = (
        f"First catch  {first / 100:.2f} s" if found else ("Timeout" if i == 799 else "Searching")
    )
    put(0, 51, event, 18, GREEN if found else video.TEXT)
    put(0, 86, "Visible range", 15, video.SUB)
    distance = run["distance"]
    now = distance[i]
    put(159, 86, f"{now:.2f} m" if np.isfinite(now) else "hidden", 15)
    x0, y0 = x, y + 113

    def xy(t, d):
        return x0 + int(236 * (t + 1) / 800), y0 + int(76 * (1 - min(d / 2.0, 1.0)))

    for d in (2.0, 1.0, 0.0):
        pen.line((xy(0, d), xy(799, d)), fill=GUIDE, width=1)
    pen.line((xy(0, 0.3), xy(799, 0.3)), fill="#7797A9")
    prev = None
    for t in range(i + 1):
        if np.isfinite(distance[t]):
            cur = xy(t, distance[t])
            if prev is not None:
                pen.line((prev, cur), fill=PALETTE[k], width=2)
            prev = cur
        else:
            prev = None
        if run["catch"][t] or run["bad"][t]:
            z = xy(t, 0.0)[0]
            pen.line((z, y0 + 81, z, y0 + 85), fill=RED if run["bad"][t] else GREEN)
    pen.line((xy(i, 0), xy(i, 2)), fill="#D4DFE6")
    put(0, 203, "0 s", 12, video.SUB)
    put(82, 203, "<0.30 m", 12, video.SUB)
    put(213, 203, "8 s", 12, video.SUB)
    violations = int(run["bad"][: i + 1].sum())
    duration = run["catch"][: i + 1].sum() / 100
    put(0, 237, "In range", 16, video.SUB)
    put(155, 237, f"{duration:4.2f} s", 16, GREEN if duration else video.TEXT)
    put(0, 270, "Violation ticks", 16, video.SUB)
    put(182, 270, f"{violations:3d}", 16, RED if violations else GREEN)


def render(file, title, runs, cyl, preview):
    m = video.model(cyl)
    data = mj.MjData(m)
    thumbnails = []
    with mj.Renderer(m, height=324, width=360) as renderer, video.encoder(file) as writer:
        for i in range(3, 800, 4):
            frame = Image.new("RGB", (1280, 720), "#101A28")
            pen = ImageDraw.Draw(frame)
            pen.text((22, 16), "3 vs 1   /   Crazyflow", font=video.font(22, True), fill=video.TEXT)
            pen.text((348, 22), title.upper(), font=video.font(17), fill="#ABD0E9")
            pen.text(
                (1052, 20), f"{(i + 1) / 100:4.2f} / 8.00 s", font=video.font(19), fill=video.TEXT
            )
            pen.rectangle((0, 60, 1279, 64), fill=GUIDE)
            pen.rectangle((0, 60, int(1279 * (i + 1) / 800), 64), fill="#61D5EF")
            for k, run in enumerate(runs):
                x, y = (k % 2) * 640, 72 + (k // 2) * 324
                view = video.arena_view(
                    m, data, renderer, run["track"], run["quat"], run["blocked"], i
                )
                frame.paste(Image.fromarray(view), (x, y))
                plot(pen, x + 380, y, i, k, run)
            pen.line((640, 72, 640, 720), fill=GUIDE, width=2)
            pen.line((0, 396, 1280, 396), fill=GUIDE, width=2)
            writer.write(frame.tobytes())
            if preview and (i - 3) % 16 == 0:
                thumbnails.append(frame.resize((944, 531), Image.Resampling.LANCZOS))
    if thumbnails:
        thumbnails[0].save(
            file.with_suffix(".gif"),
            save_all=True,
            append_images=thumbnails[1:],
            duration=160,
            loop=0,
        )


def record(args, cfg):
    seed = cfg["seeds"][0]
    low, meta = learning.read(world.LOW)
    eps = jnp.zeros((c.H, N, 3, 3))

    @jax.jit
    def fly(net, scene):
        return real.episode(low, meta["tables"], net, scene, eps, "video")[1]

    report = {"test_seed": TEST_KEY, "seed": seed, "cases": {}}
    for suite, layout in CASES:
        scene = scenes(suite)
        idx = task.SCENES.index(layout)
        runs = []
        results = {}
        for method in METHODS:
            net = c.read(args.root / method / str(seed) / "best.npz")
            episode = fly(net, scene)
            run = track_data(jax.device_get(jax.tree.map(lambda x: x[:, idx], episode)))
            runs.append(run)
            results[method] = dict(
                first_tick=run["first"],
                violations=int(run["bad"].sum()),
                in_range=int(run["catch"].sum()),
            )
        name = f"{suite}-{layout}"
        print(name, results, flush=True)
        report["cases"][suite] = dict(index=idx, layout=layout, results=results)
        render(
            args.output / f"{name}.mp4",
            f"{suite}   /   {layout.replace('_', ' ')}",
            runs,
            np.asarray(scene.cylinders[idx]),
            preview=suite == "rotated",
        )
    (args.output / "movies.json").write_text(json.dumps(report, indent=2) + "\n")
