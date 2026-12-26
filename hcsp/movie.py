"""Replay recorded closed-loop CF trajectories in MuJoCo's 3D renderer."""

import json
from functools import cache
from pathlib import Path

import imageio.v2 as iio
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
MAIN = 1008
INK = "#091828"
WHITE = "#edf7fa"
PALE = "#9cacbc"
TEAM = ("#55deff", "#ff946d")
GOLD = "#ffe36a"
TITLE = {
    "central": "Center rally",
    "diagonal": "Corner returns",
    "gust": "Reversing wind",
    "duel": "Match point",
}


def vec(v):
    return " ".join(f"{f:.6f}" for f in v)


def scene_xml():
    arena = []
    team_colors = [".1 .81 1", "1 .36 .16"]

    def box(pos, size, color):
        arena.append(f'<geom type="box" pos="{vec(pos)}" size="{vec(size)}" rgba="{color} 1"/>')

    def line(a, b, radius, color):
        arena.append(
            f'<geom type="capsule" fromto="{vec(a)} {vec(b)}" size="{radius}" rgba="{color} 1"/>'
        )

    # Two painted half-courts, side lines, center strip and attack lines.
    box((0, 0, -0.1), (200, 200, 0.08), ".047 .093 .153")
    for t, sign in enumerate([1, -1]):
        col = team_colors[t]
        floor = [".07 .25 .35", ".31 .16 .18"][t]
        box((3 * sign, 0, -0.011), (3.0, 3.0, 0.011), floor)
        box((6 * sign, 0, 0.001), (0.024, 3.02, 0.008), ".82 .89 .93")
        box((3 * sign, 0, 0.001), (0.014, 3.0, 0.008), ".58 .7 .72")
        box((6.22 * sign, 0, -0.015), (0.03, 3.02, 0.006), col)
        for yy in (-3.0, 3.0):
            box((3 * sign, yy, 0.001), (3.0, 0.022, 0.006), ".82 .89 .93")
            box((3 * sign, 1.45 * yy, -0.017), (3.0, 0.04, 0.006), col)
            for tick in range(24):
                box(
                    ((tick + 0.5) * 0.25 * sign, yy * 1.22, -0.017),
                    (0.009, 0.09 if tick % 4 == 0 else 0.04, 0.006),
                    col,
                )
    for y in (-3.0, 3.0):
        line((0, y, 0), (0, y, 2.56), 0.04, ".78 .87 .93")
        line((0, y, 2.56), (0, y, 2.75), 0.038, "1 .65 .25")
    for z in np.linspace(1.67, 2.43, 9):
        line((0, -3, z), (0, 3, z), 0.015 if z == 2.43 else 0.005, ".77 .84 .91")
    for y in np.linspace(-3, 3, 41):
        line((0, y, 1.67), (0, y, 2.43), 0.005, ".52 .68 .77")

    for i in range(6):
        col = team_colors[i // 3]
        arena.append(f'<body name="cf{i}" mocap="true">')
        arena.append('<geom type="mesh" mesh="cf21B" rgba=".78 .84 .88 1"/>')
        arena.append(f'<geom type="cylinder" pos="0 0 .05" size=".2 .004" rgba="{col} .25"/>')
        line((0, 0, 0.0), (0, 0, 0.05), 0.008, ".7 .8 .9")
        # Outer ring, a narrow bar and a center mark make tilt readable at court scale.
        points = [
            (0.191 * np.cos(a), 0.191 * np.sin(a), 0.05) for a in np.linspace(0, 2 * np.pi, 17)
        ]
        for a, b in zip(points, points[1:]):
            line(a, b, 0.009, col)
        line((-0.18, 0, 0.05), (0.18, 0, 0.05), 0.007, col)
        line((0, -0.18, 0.05), (0, 0.18, 0.05), 0.007, col)
        arena.append("</body>")
    arena.append(
        '<body name="ball" mocap="true"><geom type="sphere" size=".1" material="gold"/></body>'
    )
    mesh = Path("assets/drones/assets/cf21B/cf21B_fused.stl").resolve()
    return f"""<mujoco model="3v3">
    <visual>
      <global offwidth="{W}" offheight="{H}" fovy="35"/>
      <quality offsamples="2" shadowsize="1024" numslices="12" numstacks="8"/>
      <headlight ambient=".55 .55 .55" diffuse=".52 .52 .52" specular=".1 .1 .1"/>
      <map znear=".001" zfar="18"/>
    </visual>
    <statistic extent="16" center="0 0 2.5"/>
    <asset>
      <texture type="skybox" builtin="gradient" rgb1=".04 .09 .15" rgb2=".11 .19 .28"
               width="256" height="1536"/>
      <mesh name="cf21B" file="{mesh}" scale=".001 .001 .001"/>
      <material name="gold" rgba="1 .78 .075 1" emission=".45"/>
    </asset>
    <worldbody>
      <light pos="0 0 10" dir="0 0 -1" type="directional" diffuse=".38 .38 .38" castshadow="false"/>
      {"".join(arena)}
    </worldbody>
    </mujoco>"""


@cache
def font(size, bold=False):
    filename = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{filename}", size)


def overlay(img, frame, events, velocity, ball, case, episode):
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, W, 58), fill=INK)
    draw.rectangle((0, H - 54, W, H), fill=INK)
    draw.rectangle((24, 19, 29, 39), fill=GOLD)
    draw.text((44, 28), "CF21B    /    3v3", fill=WHITE, font=font(20, True), anchor="lm")
    draw.text(
        (250, 29),
        f"{TITLE[case]}     ·     EP {episode:03d}",
        fill=PALE,
        font=font(19),
        anchor="lm",
    )
    now = (frame + 1) / 100
    hits = events[: frame + 1, 0]
    contacts = np.flatnonzero(hits >= 0)
    draw.text(
        (W - 28, 29), f"{now:05.2f}  /  15.00 s", font=font(22, True), fill=WHITE, anchor="rm"
    )
    draw.text(
        (W - 256, 29), f"{len(contacts):02d}   TOUCHES", font=font(17, True), fill=GOLD, anchor="rm"
    )
    status = "Serve toss"
    color = GOLD
    if len(contacts):
        player = int(hits[contacts[-1]])
        role = ["Pass", "Set", "Attack"][player % 3] if len(contacts) > 1 else "Serve"
        status = ["Blue", "Coral"][player // 3] + "    /    " + role
        color = TEAM[player // 3]
    if frame == len(events) - 1:
        near, far = events[-1, 2:4]
        status = "Blue wins" if near else "Coral wins" if far else "Draw   /   Time limit"
        color = TEAM[0] if near else TEAM[1] if far else WHITE
    draw.text((26, H - 26), status, fill=color, font=font(19, True), anchor="lm")
    draw.text(
        (W / 2, H - 26), "Crazyflow   /   MuJoCo replay", fill=PALE, font=font(16), anchor="mm"
    )
    draw.text(
        (W - 28, H - 26),
        f"Ball    {ball[frame, 2]:.2f} m     ·     {np.linalg.norm(velocity[frame]):.2f} m/s",
        fill=WHITE,
        font=font(18),
        anchor="rm",
    )
    draw.rectangle((0, H - 56, W * now / 15, H - 54), fill=GOLD)


def trail(scene, ball, frame):
    for k in range(17):
        idx = frame - 3 * k
        if idx < 3:
            break
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([1.0, 0.83, 0.22, 1.0 - k / 17], np.float32),
        )
        mj.mjv_connector(
            geom,
            mj.mjtGeom.mjGEOM_CAPSULE,
            0.032 * (1 - k / 18),
            ball[idx].astype(float),
            ball[idx - 3].astype(float),
        )
        scene.ngeom += 1


def dashboard(img, frame, events, x, ball, cam, model, data, detail):
    """A court-level close-up and synchronized top view for the same frame."""
    draw = ImageDraw.Draw(img)
    contact = np.flatnonzero(events[:, 0] >= 0)
    recent = contact[contact <= frame]
    future = contact[contact > frame + 17]
    current = contact[contact <= frame + 17]
    target = future[0] if len(future) else current[-1] if len(current) else None
    actor = int(events[target, 0]) if target is not None else 0
    if len(current) and frame - current[-1] < 17:
        actor = int(events[current[-1], 0])
    cam.lookat[:] = x[frame, actor, :3] + np.array([0, 0, 0.055])
    cam.azimuth = 113 if actor < 3 else 67
    cam.elevation = 6.0
    cam.distance = 0.575
    detail.update_scene(data, camera=cam)
    img.paste(Image.fromarray(detail.render()), (MAIN + 12, 116))
    label = ["BLUE", "CORAL"][actor // 3] + f"    /    CF {actor % 3 + 1:02d}"
    draw.text((MAIN + 17, 88), label, font=font(16, True), fill=TEAM[actor // 3], anchor="lm")
    draw.text((W - 18, 88), "CAM", font=font(13), fill=PALE, anchor="rm")
    draw.text((MAIN + 16, 334), "COURT", font=font(14, True), fill=PALE, anchor="lm")
    draw.text((W - 18, 334), "12 × 6 m", font=font(14), fill=PALE, anchor="rm")
    cx, cy = MAIN + 136, 419
    draw.rectangle((cx - 114, cy - 57, cx + 114, cy + 57), outline="#648498")
    draw.line((cx, cy - 56, cx, cy + 56), fill="#648498")
    for i, pos in enumerate(x[frame]):
        px, py = cx + 19 * pos[0], cy - 19 * pos[1]
        draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=TEAM[i // 3])
    px, py = cx + 19 * ball[frame, 0], cy - 19 * ball[frame, 1]
    draw.ellipse((px - 4, py - 4, px + 4, py + 4), fill=GOLD)
    draw.text((MAIN + 16, 516), "LAST TOUCHES", font=font(14, True), fill=PALE, anchor="lm")
    for row, idx in enumerate(recent[-3:][::-1]):
        player = int(events[idx, 0])
        role = ["Pass", "Set", "Attack"][player % 3] if idx != recent[0] else "Serve"
        line = ["Blue", "Coral"][player // 3] + "   /   " + role
        y = 553 + 34 * row
        draw.text((MAIN + 16, y), line, fill=TEAM[player // 3], font=font(16, True), anchor="lm")
        draw.text((W - 18, y), f"{(idx + 1) * 0.01:.2f} s", fill=WHITE, font=font(15), anchor="rm")


def render(renderer, detail, model, data, cam, case, episode, frame, x, ball, velocity, events):
    data.mocap_pos[:6] = x[frame, :, :3]
    data.mocap_pos[-1] = ball[frame]
    data.mocap_quat[:6] = x[frame, :, [6, 3, 4, 5]].T
    mj.mj_forward(model, data)
    cam.lookat[:] = (0, 0, 1.95)
    cam.azimuth = {"central": 85, "diagonal": 72, "duel": 100, "gust": 112}[case]
    cam.elevation = {"central": -19, "diagonal": -30, "duel": -21, "gust": -28}[case]
    cam.distance = {"central": 17.7, "diagonal": 19.1, "duel": 18.0, "gust": 19.1}[case]
    renderer.update_scene(data, camera=cam)
    trail(renderer.scene, ball, frame)
    img = Image.new("RGB", (W, H), INK)
    img.paste(Image.fromarray(renderer.render()))
    overlay(img, frame, events, velocity, ball, case, episode)
    dashboard(img, frame, events, x, ball, cam, model, data, detail)
    return img


def record(args):
    reports = json.loads((args.input / "metrics.json").read_text())["cases"]
    model = mj.MjModel.from_xml_string(scene_xml())
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(model, cam)
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        mj.Renderer(model, width=MAIN, height=H) as renderer,
        mj.Renderer(model, width=248, height=184) as detail,
    ):
        for case in [args.case] if args.case else TITLE:
            with np.load(args.input / f"{case}.npz", allow_pickle=False) as src:
                x, ball, velocity, events = (src[k] for k in ("x", "ball", "velocity", "events"))
            episode = reports[case]["clip"]["episode"]
            path = args.output / f"{case}.mp4"
            indices = list(range(3, len(events) - 1, 4)) + [len(events) - 1]
            preview = []
            with iio.get_writer(
                path,
                fps=25,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=2,
                ffmpeg_log_level="error",
                output_params=["-movflags", "+faststart", "-threads", "3", "-crf", "20"],
            ) as writer:
                for count, frame in enumerate(indices):
                    img = render(
                        renderer,
                        detail,
                        model,
                        data,
                        cam,
                        case,
                        episode,
                        frame,
                        x,
                        ball,
                        velocity,
                        events,
                    )
                    writer.append_data(np.asarray(img))
                    if case == "diagonal" and count % 3 == 0 and count < 165:
                        preview.append(img.resize((640, 360), Image.Resampling.LANCZOS))
                    if frame == indices[-1]:
                        # Hold the final decision briefly.
                        for _ in range(18):
                            writer.append_data(np.asarray(img))
            if preview:
                preview[0].save(
                    args.output / "preview.gif",
                    save_all=True,
                    append_images=preview[1:],
                    duration=120,
                    loop=0,
                    optimize=True,
                )
            print(path, flush=True)
