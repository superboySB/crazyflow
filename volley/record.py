"""Headless MuJoCo replays from Crazyflow positions, attitudes and adjudicated hits."""

import subprocess
from argparse import ArgumentParser
from functools import cache
from pathlib import Path

import jax
import mujoco as mj
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image, ImageDraw, ImageFont

from . import evaluate, plant, ppo, rally, rules
from .storage import read, write

WIDTH, HEIGHT = 1600, 900
MAIN, VIEW = 1220, 668
COLOR = ("#49d4e5", "#fe8f73")
METAL = (".12 .83 .95", "1 .41 .25")
WHITE = "#e8f6fa"
PALE = "#96adbb"
GOLD = "#ffda61"
INK = "#0d1b29"
LAYER = "#162c3b"
GREEN = "#9adb92"
TITLE = {"attack": "Set & spike", "juggle": "Partner rally", "duel": "Head to head"}
METHOD = {"large": "MAPPO  8192", "small": "MAPPO  4096", "ma": "MA-BPTT", "opening": "Opening PPO"}
CLIPS = {
    "attack": ("attack", "large", "nominal", 0),
    "attack-gust": ("attack", "large", "gust", 0),
    "attack-ma": ("attack", "ma", "nominal", 0),
    "juggle": ("juggle", "large", "nominal", 0),
    "juggle-opening": ("juggle", "opening", "nominal", 0),
    "juggle-gust": ("juggle", "large", "gust", 0),
    "duel": ("duel", "large", "nominal", 0),
    "duel-gust": ("duel", "large", "gust", 3),
    "cross": ("duel", "large", "nominal", None),
}
CLIP_KEY = 470291


def vec(v):
    return " ".join(f"{x:.6f}" for x in v)


def xml(task):
    shapes = []

    def line(a, b, radius, color):
        shapes.append(
            f'<geom type="capsule" fromto="{vec(a)} {vec(b)}" size="{radius}" rgba="{color} 1"/>'
        )

    def box(pos, half, color):
        shapes.append(f'<geom type="box" pos="{vec(pos)}" size="{vec(half)}" rgba="{color} 1"/>')

    def ring(center, r, weight, color, num):
        pts = np.array(center) + r * np.stack(
            [
                np.cos(np.linspace(0, 2 * np.pi, num + 1)),
                np.sin(np.linspace(0, 2 * np.pi, num + 1)),
                np.zeros(num + 1),
            ],
            -1,
        )
        for start, end in zip(pts[:-1], pts[1:]):
            line(start, end, weight, color)

    length, width, high = (3.0, 1.5, 0.76) if task == "duel" else (9.0, 4.5, 1.0)
    box((0, 0, -0.10), (120.0, 120.0, 0.075), ".039 .082 .126")
    for t, x in enumerate((length, -length)):
        box((x / 2, 0, -0.01), (length / 2, width, 0.01), [".055 .245 .28", ".21 .162 .17"][t])
        box((x, 0, 0.002), (0.016, width, 0.004), ".7 .8 .8")
        box((x / 3, 0, 0.002), (0.009, width, 0.004), ".32 .44 .52")
        for y in (-width, width):
            box((x / 2, y, 0.002), (length / 2, 0.014, 0.004), ".71 .84 .9")
            box((x / 2, y * 1.04, -0.022), (length / 2, 0.028, 0.004), METAL[t])
            for u in range(int(length) * 4):
                box(
                    (np.sign(x) * (u + 0.5) * 0.25, y * 1.15, -0.023),
                    (0.007, 0.065 if u % 4 == 0 else 0.025, 0.003),
                    ".48 .63 .68",
                )
    box((0.0, 0.0, 0.002), (0.015, width, 0.004), ".66 .8 .8")
    for y in (-width, width):
        line((0, y, 0), (0, y, 2.48), 0.031, ".77 .84 .9")
        line((0, y, 2.48), (0, y, 2.76), 0.027, ".94 .55 .25")
    for z in np.linspace(2.43 - high, 2.43, 8):
        line((0, -width, z), (0, width, z), 0.015 if z == 2.43 else 0.003, ".64 .72 .78")
    for y in np.linspace(-width, width, int(width) * 12 + 8):
        line((0, y, 2.43 - high), (0, y, 2.43), 0.004, ".47 .57 .63")
    if task == "attack":
        ring((-4.5, 0, 0.015), 1.0, 0.024, ".65 .96 .38", 52)
        ring((-4.5, 0, 0.014), 0.18, 0.012, ".6 .86 .39", 24)
        for a in (1, -1):
            line((-4.5 + 0.2 * a, 0, 0.012), (-4.5 + 0.48 * a, 0, 0.012), 0.013, ".65 .92 .42")
            line((-4.5, 0.2 * a, 0.012), (-4.5, 0.48 * a, 0.012), 0.013, ".65 .92 .42")
    if task == "juggle":
        for z in np.arange(0.12, 4.0, 0.28):
            line((4.5, 0.0, z), (4.5, 0.0, z + 0.12), 0.012, ".32 .58 .65")
        line((4.5, -0.42, 4.0), (4.5, 0.42, 4.0), 0.021, ".61 .98 .44")
        for k in (-1, 1):
            line((4.5, k * 0.42, 4.0), (4.5, k * 0.42, 4.19), 0.015, ".61 .98 .44")
    for i, xyz in enumerate(rules.ANCHORS[task]):
        ring((float(xyz[0]), float(xyz[1]), 0.01), 0.50, 0.012, METAL[i], 28)
    for i, color in enumerate(METAL):
        shapes.append(f'<body name="drone{i}" mocap="true">')
        shapes.append('<geom type="mesh" mesh="cf21B" rgba=".78 .84 .88 1"/>')
        shapes.append(f'<geom type="cylinder" pos="0 0 .05" size=".2 .004" rgba="{color} .17"/>')
        ring((0.0, 0.0, 0.05), 0.192, 0.008, color, 20)
        line((0, 0, 0), (0, 0, 0.05), 0.008, ".72 .8 .86")
        for tx, ty in ((0.188, 0.0), (0.0, 0.188)):
            line((-tx, -ty, 0.05), (tx, ty, 0.05), 0.005, color)
        shapes.append("</body>")
    shapes.append(
        '<body name="ball" mocap="true"><geom type="sphere" size=".1" material="gold"/></body>'
    )
    mesh = Path("assets/drones/assets/cf21B/cf21B_fused.stl").resolve()
    return f"""<mujoco model="VolleyBots">
    <visual>
      <global offwidth="{WIDTH}" offheight="{HEIGHT}" fovy="35"/>
      <quality offsamples="2" shadowsize="1024" numslices="12" numstacks="8"/>
      <headlight ambient=".51 .52 .54" diffuse=".52 .52 .52" specular=".13 .13 .13"/>
      <map znear=".001" zfar="18"/>
    </visual>
    <statistic extent="16" center="0 0 2.5"/>
    <asset>
      <texture type="skybox" builtin="gradient" rgb1=".04 .09 .15" rgb2=".11 .19 .28"
               width="256" height="1536"/>
      <mesh name="cf21B" file="{mesh}" scale=".001 .001 .001"/>
      <material name="gold" rgba="1 .76 .10 1" emission=".42"/>
    </asset>
    <worldbody>
      <light pos="0 0 10" dir="0 0 -1" type="directional" diffuse=".38 .38 .38" castshadow="false"/>
      {"".join(shapes)}
    </worldbody>
    </mujoco>"""


@cache
def font(size, bold=False):
    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{family}", size)


def trail(scene, ball, idx):
    for k in range(25):
        end = idx - 2 * k
        if end < 2:
            break
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([1.0, 0.78, 0.18, 1.0 - k / 25], np.float32),
        )
        mj.mjv_connector(
            geom,
            mj.mjtGeom.mjGEOM_CAPSULE,
            0.024 * (1.0 - k / 29),
            ball[end - 2].astype(float),
            ball[end].astype(float),
        )
        scene.ngeom += 1


def label(pen, x, y, text, size=18, col=WHITE, bold=False, anchor="lm"):
    pen.text((x, y), text, fill=col, font=font(size, bold), anchor=anchor)


def panel(img, detail, cam, data, task, idx, x, b, v, contacts, events):
    pen = ImageDraw.Draw(img)
    start = MAIN + 24
    all_hits = np.flatnonzero(events[:, 0] >= 0)
    upcoming = all_hits[all_hits >= idx - 17]
    follow = upcoming[0] if len(upcoming) else all_hits[-1] if len(all_hits) else 0
    current = max(int(events[follow, 0]), 0)
    normal = data.xmat[data.body(f"drone{current}").id].reshape(3, 3)[:, 2]
    cam.lookat[:] = x[idx, current, :3] + 0.043 * normal
    cam.distance = 0.60 + 0.16 * (1.0 - float(normal[2] ** 2))
    cam.elevation = 3.0
    cam.azimuth = 65.0 if current else 114.0
    detail.update_scene(data, camera=cam)
    img.paste(Image.fromarray(detail.render()), (start, 160))
    label(pen, start, 127, f"CF21B   /   {current + 1:02d}", 19, COLOR[current], True)
    label(pen, WIDTH - 24, 127, "RACKET", 16, PALE, anchor="rm")
    label(pen, start, 403, "TOP VIEW", 17, PALE, True)
    label(pen, WIDTH - 24, 403, "6 × 3 m" if task == "duel" else "18 × 9 m", 17, PALE, anchor="rm")
    cx, cy = MAIN + 190, 508
    scale = 161 / (3 if task == "duel" else 9)
    pen.rectangle((cx - 161, cy - 80, cx + 161, cy + 80), outline="#416073", width=2)
    pen.line((cx, cy - 80, cx, cy + 80), fill="#507380", width=2)
    if task == "attack":
        px = cx - 4.5 * scale
        pen.ellipse((px - scale, cy - scale, px + scale, cy + scale), outline=GREEN, width=2)
    for i, pos in enumerate(x[idx]):
        px, py = cx + scale * pos[0], cy - scale * pos[1]
        pen.ellipse((px - 6, py - 6, px + 6, py + 6), fill=COLOR[i])
    px, py = cx + scale * b[idx, 0], cy - scale * b[idx, 1]
    pen.ellipse((px - 5, py - 5, px + 5, py + 5), fill=GOLD)
    label(pen, start, 625, "LAST CONTACTS", 17, PALE, True)
    for i, k in enumerate(contacts[-3:][::-1]):
        hitter = int(events[k, 0])
        y = 666 + i * 39
        label(pen, start, y, f"CF {hitter + 1:02d}", 18, COLOR[hitter], True)
        label(pen, start + 98, y, f"{np.linalg.norm(v[k]):.2f} m/s", 18)
        label(pen, WIDTH - 24, y, f"{(k + 1) / 100:.2f} s", 18, PALE, anchor="rm")
    label(pen, start, 803, "BALL HEIGHT", 17, PALE, True)
    label(pen, WIDTH - 24, 803, f"{b[idx, 2]:.2f} m", 20, GOLD, True, "rm")
    label(pen, start, 855, "BALL SPEED", 17, PALE, True)
    label(pen, WIDTH - 24, 855, f"{np.linalg.norm(v[idx]):.2f} m/s", 20, GOLD, True, "rm")


def footer(img, task, idx, b, events, contacts, name):
    pen = ImageDraw.Draw(img)
    last = idx == len(events) - 1
    current = events[: idx + 1]
    num = len(contacts)
    code = events[-1, 5]
    state = "In play"
    color = WHITE
    if task == "attack":
        state = "Drop" if num == 0 else "Set" if num == 1 else "Spike"
        if num == 2 and current[:, 4].any():
            state = "Downward spike"
        if last:
            won = bool(events[-1, 3])
            state = "Target hit" if won else "Off target"
            color = GREEN if won else COLOR[1]
        txt = "1 m target"
    elif task == "juggle":
        above = int(current[:, 2].sum())
        count = int(current[:, 1].sum())
        state = f"Above 4 m   {above} / {count}"
        color = GREEN
        txt = "Time limit" if last and not code else "Fault" if last else "Alternating turns"
    else:
        if last:
            winner = events[-1, 6]
            state = "Draw" if winner == 0 else "Blue wins" if winner == 1 else "Coral wins"
            color = WHITE if winner == 0 else COLOR[0] if winner == 1 else COLOR[1]
        txt = (
            "Cross-play" if name == "cross" else "Coral PPO" if name == "duel-gust" else "Blue PPO"
        )
    label(pen, 30, 796, state, 22, color, True)
    label(pen, 30, 849, f"{num:02d} hits   ·   {txt}", 16, PALE)
    left, right = 345, MAIN - 32
    top, base = 786, 873
    end = len(events)

    def x(f):
        return left + (right - left) * (f + 1) / end

    def y(z):
        return base - (base - top) * z / 6.5

    for height in (0, 2, 4, 6):
        pen.line((left, y(height), right, y(height)), fill="#334c5c")
        label(pen, left - 15, y(height), f"{height} m", 12, PALE, anchor="rm")
    if task == "juggle":
        for i in range(left, right - 5, 11):
            pen.line((i, y(4), i + 4, y(4)), fill=GREEN)
    pts = [(x(k), y(b[k, 2])) for k in range(0, idx, 2)] + [(x(idx), y(b[idx, 2]))]
    if len(pts) > 1:
        pen.line(pts, fill=GOLD, width=3)
    for f in contacts:
        px, py = x(f), y(b[f, 2])
        pen.ellipse((px - 4, py - 4, px + 4, py + 4), fill=COLOR[int(events[f, 0])])
    pen.line((x(idx), top, x(idx), base), fill=PALE, width=1)


def render(task, name, method, condition, idx, trace, renderer, detail, model, data, cam):
    x, b, v, events = trace
    data.mocap_pos[:2] = x[idx, :, :3]
    data.mocap_pos[-1] = b[idx]
    data.mocap_quat[:2] = x[idx, :, [6, 3, 4, 5]].T
    mj.mj_forward(model, data)
    target, cam.azimuth, cam.elevation, cam.distance = {
        "attack": ((-1.25, 0.0, 2.32), 106.0, -18.0, 13.0),
        "juggle": ((4.5, 0.0, 2.3), 168.0, -10.0, 10.7),
        "duel": ((0.0, 0.0, 1.95), 105.0, -13.0, 8.3),
    }[task]
    cam.lookat[:] = target
    renderer.update_scene(data, camera=cam)
    trail(renderer.scene, b, idx)
    img = Image.new("RGB", (WIDTH, HEIGHT), INK)
    img.paste(Image.fromarray(renderer.render()), (0, 92))
    pen = ImageDraw.Draw(img)
    pen.rectangle((MAIN, 92, WIDTH, HEIGHT), fill=LAYER)
    pen.rectangle((30, 29, 37, 63), fill=GOLD)
    label(pen, 53, 46, "VOLLEYBOTS", 24, WHITE, True)
    label(pen, 282, 46, TITLE[task], 26, COLOR[0], True)
    desc = (
        "Cross-play  8192 / 4096"
        if name == "cross"
        else METHOD[method]
        + "    /    "
        + ("Reversing wind" if condition == "gust" else "Standard")
    )
    label(pen, 648, 46, desc, 20, PALE)
    label(
        pen,
        WIDTH - 28,
        46,
        f"{(idx + 1) / 100:05.2f}  /  {len(events) / 100:05.2f} s",
        24,
        WHITE,
        True,
        "rm",
    )
    contacts = np.flatnonzero(events[: idx + 1, 0] >= 0)
    label(pen, 28, 126, "Crazyflow  /  MuJoCo", 16, PALE)
    panel(img, detail, cam, data, task, idx, x, b, v, contacts, events)
    footer(img, task, idx, b, events, contacts, name)
    return img


def simulate(task, base, source, seed, method, condition, match, desired):
    p, low = base

    def weights(m):
        path = evaluate.folder(source, task, m, seed)
        evaluate.verified(path)
        return ppo.load(path / "best.npz")

    opening = None
    if method == "opening":
        evaluate.verified(source / "court")
        opening = (weights(method), ppo.load(source / "court" / "best.npz"))
        params = weights("large")
    else:
        params = weights(method)
    rival = weights("small") if match else params

    def replay(a, b):
        return rally.play(
            task,
            p,
            low,
            a,
            b,
            jax.random.key(CLIP_KEY),
            128,
            evaluate.LEVELS[condition],
            0.0,
            2 if match else 4,
            rules.HORIZON[task],
            record=True,
            train=False,
            opening=opening,
        )

    state, world, _, trace = jax.jit(replay)(params, rival)
    idx = desired
    if desired is None:
        mask = (np.asarray(state.outcome) != 0) & (np.asarray(world.learner) == 0)
        reached = np.where(mask, np.asarray(state.count), -1)
        idx = int(np.argmax(reached))
    end = int(state.duration[idx])
    metadata = dict(
        episode=idx,
        seed=seed,
        method=method,
        condition=condition,
        task=task,
        near=bool(world.learner[idx] == 0),
        frames=end,
        contacts=int(state.count[idx]),
        crosses=int(state.crosses[idx]),
        high=int(state.highs[idx]),
        target=bool(state.target[idx]),
        downward=bool(state.downward[idx]),
        outcome=int(state.outcome[idx]),
        code=int(state.code[idx]),
    )
    trace = tuple(np.asarray(x[:end, idx]) for x in trace)
    return metadata, trace


def film(name, args, base):
    task, method, condition, desired = CLIPS[name]
    metadata, trace = simulate(
        task, base, args.source, args.seed, method, condition, name == "cross", desired
    )
    print(name, metadata, flush=True)
    model = mj.MjModel.from_xml_string(xml(task))
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    path = args.output / f"{name}.mp4"
    n = len(trace[-1])
    indices = [*range(3, n - 1, 4), n - 1]
    poster = {"attack": 0.70, "duel": 0.44, "juggle": 0.49}[task]
    middle = indices[int(len(indices) * poster)]
    if args.still:
        indices = [middle, n - 1]
    with (
        mj.Renderer(model, width=MAIN, height=VIEW) as renderer,
        mj.Renderer(model, width=332, height=214) as detail,
    ):
        equipment = (renderer, detail, model, data, cam)
        if args.still:
            for i in indices:
                img = render(task, name, method, condition, i, trace, *equipment)
                img.save(args.output / f"{name}-{i}.png")
            return metadata
        # Absolute executable and close_fds=False let Python use posix_spawn on Linux.
        # Avoid forking the multi-threaded JAX process to start FFmpeg.
        command = [
            get_ffmpeg_exe(),
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-pix_fmt",
            "rgb24",
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-threads",
            "3",
            "-crf",
            "18",
            str(path),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, close_fds=False) as video:
            for i in indices:
                img = render(task, name, method, condition, i, trace, *equipment)
                if i == middle:
                    img.save(args.output / f"{name}.png")
                rgb = img.tobytes()
                for _ in range(18 if i == n - 1 else 1):
                    video.stdin.write(rgb)
        if video.returncode:
            raise subprocess.CalledProcessError(video.returncode, command)
    return metadata


def preview(path):
    """A three-panel excerpt aligned on release. Sample the 25 fps video every 3 frames."""
    names = ("juggle-opening", "attack", "cross")
    titles = ("01    First shot & return", "02    Set & spike", "03    Cross-play")
    frames = [Image.new("RGB", (1152, 264), INK) for _ in range(24)]
    for i, name in enumerate(names):
        left = 384 * i + 6
        command = [
            get_ffmpeg_exe(),
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(path / f"{name}.mp4"),
            "-an",
            "-vf",
            f"crop={MAIN}:{VIEW}:0:92,scale=372:204:flags=lanczos",
            "-frames:v",
            "72",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        raw = subprocess.run(command, stdout=subprocess.PIPE, close_fds=False, check=True).stdout
        pics = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 204, 372, 3)
        for t, dest in enumerate(frames):
            pic = Image.fromarray(pics[min(t * 3, len(pics) - 1)])
            dest.paste(pic, (left, 52))
            pen = ImageDraw.Draw(dest)
            label(pen, left + 8, 26, titles[i], 17, [COLOR[0], GOLD, COLOR[1]][i], True)
    frames[0].save(
        path / "preview.gif", save_all=True, append_images=frames[1:], loop=0, duration=120
    )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/replay"))
    parser.add_argument("--clips", nargs="+", choices=list(CLIPS), default=list(CLIPS))
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--still", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    d = args.source / "skill"
    evaluate.verified(d)
    base = (plant.load_vehicle(d / "vehicle.toml", d / "controller.toml"), ppo.load(d / "best.npz"))
    dest = args.output / ("stills.json" if args.still else "clips.json")
    previous = read(dest) if dest.exists() else {}
    rows = previous["rows"] if previous.get("key") == CLIP_KEY else {}
    rows.update({name: film(name, args, base) for name in args.clips})
    write(dest, dict(key=CLIP_KEY, rows=rows))
    if not args.still and all(
        (args.output / f"{c}.mp4").exists() for c in ("cross", "juggle-opening", "attack")
    ):
        preview(args.output)


if __name__ == "__main__":
    main()
