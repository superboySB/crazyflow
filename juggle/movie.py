"""Dual-camera MuJoCo replay of actual 50 Hz poses, with a synchronized altitude trace."""

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .physics import DT, OFFSET, RACKET, RADIUS
from .task import SUITES

INK = "#163043"
MUTED = "#486475"
TEAL = "#007D81"
ORANGE = "#D04B18"
TITLES = {
    "nominal": "Nominal drop",
    "elastic": "Random restitution",
    "gust": "Reversing wind",
    "lag": "Delayed velocity",
    "original": "Original mass  /  failure",
}


def scene(mass):
    xml = Path("assets/drones/cf21B_500.xml")
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", str(xml.parent.resolve() / "assets"))
    root.append(
        ET.fromstring("""<visual>
      <global offwidth="800" offheight="640" fovy="42"/>
      <quality offsamples="2"/>
      <map znear="0.001" zfar="15"/>
      <headlight ambient=".60 .60 .60" diffuse=".46 .46 .46" specular=".15 .15 .15"/>
    </visual>""")
    )
    asset = root.find("asset")
    asset.append(
        ET.fromstring("""<texture type="skybox" builtin="gradient" width="128" height="128"
        rgb1=".65 .82 .88" rgb2=".94 .96 .98"/>""")
    )
    world = root.find("worldbody")
    world.remove(world.find("body[@name='drone_fused']"))
    drone = world.find("body[@name='drone']")
    for node in drone.findall("geom[@class='collision']"):
        drone.remove(node)
    drone.append(ET.fromstring("<freejoint/>"))
    for prop in drone.findall("body"):
        prop.remove(prop.find("geom"))
        ET.SubElement(prop, "geom", type="cylinder", size=".0275 .0012", rgba=".39 .77 .19 .48")
    for x in (-0.02, 0.02):
        for y in (-0.02, 0.02):
            ET.SubElement(
                drone,
                "geom",
                type="cylinder",
                pos=f"{x} {y} .034",
                size=".002 .018",
                rgba=".12 .25 .32 1",
            )
    ET.SubElement(
        drone,
        "geom",
        type="cylinder",
        pos=f"0 0 {OFFSET - 0.0025}",
        size=f"{RACKET} .0025",
        rgba=".02 .55 .57 1",
    )
    ET.SubElement(
        drone, "geom", type="cylinder", pos=f"0 0 {OFFSET}", size=".017 .0001", rgba=".8 1 .96 1"
    )
    world.append(
        ET.fromstring(f"""<body name="ball">
        <freejoint/><inertial pos="0 0 0" mass="{mass}" diaginertia="1e-5 1e-5 1e-5"/>
        <geom type="sphere" size="{RADIUS}" rgba=".97 .29 .085 1"/>
    </body>""")
    )

    # Court marking at the scoring height, safely behind the flight volume.
    def box(x, y, z, dx, dy, dz, color):
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=f"{x} {y} {z}",
            size=f"{dx} {dy} {dz}",
            rgba=color,
            contype="0",
            conaffinity="0",
        )

    box(0.0, 0.60, 1.25, 4.0, 0.005, 2.0, ".77 .84 .87 1")
    box(0.0, 0.59, 1.725, 3.0, 0.004, 0.125, ".59 .79 .79 1")
    for i in range(-12, 13):
        box(i * 0.2, 0.58, 1.25, 0.001, 0.001, 2.0, ".65 .75 .78 1")
    for i in range(16):
        box(0.0, 0.58, i * 0.2, 3.0, 0.001, 0.001, ".65 .75 .78 1")
    for z in (1.60, 1.85):
        box(0.0, 0.57, z, 3.0, 0.001, 0.002, ".22 .55 .55 1")
    box(0.0, 0.0, -0.025, 4.0, 4.0, 0.025, ".66 .76 .78 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@lru_cache(None)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def text(draw, xy, value, size=18, color=INK, bold=False, anchor="lt"):
    draw.text(xy, value, font=font(size, bold), fill=color, anchor=anchor)


def camera(target, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def chart(draw, poses, trace, index):
    left, right = 740, 1225

    def x(i):
        return left + (right - left) * i * DT / 10.0

    def y(z):
        return 654 - 66 * z

    draw.rectangle((left, y(1.85), right, y(1.6)), fill="#DCEFEF")
    for level in (0.0, 1.0, 2.0):
        draw.line((left, y(level), right, y(level)), fill="#CEDADF", width=1)
        text(draw, (728, y(level)), f"{level:g}", 14, MUTED, anchor="rm")
    for t in (0, 2, 4, 6, 8, 10):
        text(draw, (x(t / DT), 665), f"{t}s", 14, MUTED, anchor="mt")
    for col, color in ((9, ORANGE), (2, TEAL)):
        line = [(x(j), y(z)) for j, z in enumerate(poses[: index + 1, col])]
        if len(line) > 1:
            draw.line(line, color, width=3, joint="curve")
        X, Y = line[-1]
        draw.ellipse((X - 4, Y - 4, X + 4, Y + 4), fill=color)
    for j in np.flatnonzero(trace["true_hit"][:index]):
        X = x(j + 1)
        draw.line((X, 641, X, 653), fill=TEAL, width=3)


def movie(trace, path, preview):
    suite = trace["suite"].item()
    poses = np.vstack((trace["initial"], trace["pose"]))
    model = scene(float(trace["mass"]))
    data = mujoco.MjData(model)
    n = len(poses) - 1
    rate = 50 if n >= 150 else 10
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (1280, 720),
        fps=rate,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-preset", "fast", "-crf", "19", "-movflags", "+faststart"],
        quality=None,
    )
    writer.send(None)
    gif = []
    centre = (np.max(poses[:, 9]) + np.min(poses[:, 2])) / 2
    distance = max(2.0, (np.max(poses[:, 9]) - np.min(poses[:, 2]) + 0.36) / 0.76)
    overview = camera([0.0, 0.0, centre], distance, 90, 0)
    overview.orthographic = 1
    with (
        mujoco.Renderer(model, height=584, width=632) as wide,
        mujoco.Renderer(model, height=290, width=552) as close,
    ):
        for index in [*range(0, n), n]:
            pose = poses[index]
            data.qpos[:] = np.r_[pose[:3], pose[6], pose[3:6], pose[7:], 1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(model, data)
            follow = camera(pose[:3] + [0.0, 0.0, 0.052], 0.31, 118, -14)
            model.vis.global_.fovy = distance * 0.76
            wide.update_scene(data, camera=overview)
            model.vis.global_.fovy = 42
            close.update_scene(data, camera=follow)
            frame = Image.new("RGB", (1280, 720), "#F7FAFA")
            frame.paste(Image.fromarray(wide.render()), (32, 103))
            frame.paste(Image.fromarray(close.render()), (696, 103))
            draw = ImageDraw.Draw(frame)
            text(draw, (32, 21), "CRAZYFLOW    /    SINGLE JUGGLE", 15, TEAL, True)
            text(draw, (32, 49), TITLES[suite], 30, INK, True)
            text(
                draw,
                (1248, 23),
                f"cf21B_500     /     {float(trace['mass']) * 1000:g} g"
                f"     /     e = {float(trace['restitution']):.3f}",
                19,
                INK,
                True,
                "rt",
            )
            speed = "1x" if rate == 50 else "0.2x"
            text(
                draw,
                (1248, 57),
                f"MuJoCo replay    ·    {speed}    ·    t = {index * DT:05.2f} s",
                18,
                MUTED,
                anchor="rt",
            )
            draw.rectangle((48, 119, 218, 151), fill=INK)
            text(draw, (60, 128), "COURT   /   50 Hz", 15, "white", True)
            draw.rectangle((709, 116, 867, 149), fill=INK)
            text(draw, (722, 126), "RACKET CAM", 15, "white", True)
            hits = trace["true_hit"][:index].sum()
            impulses = trace["contacts"][:index].sum()
            for x, label, value, color in (
                (696, "VALID HITS", str(hits), TEAL),
                (874, "IMPULSES", str(impulses), INK),
                (1050, "BALL HEIGHT", f"{pose[9]:.2f} m", ORANGE),
            ):
                text(draw, (x, 411), label, 14, MUTED, True)
                text(draw, (x, 434), value, 26, color, True)
            text(draw, (696, 480), "HEIGHT   /   m", 14, INK, True)
            text(draw, (1230, 480), "Target apex  1.60–1.85 m", 14, MUTED, anchor="rt")
            chart(draw, poses, trace, index)
            if index > 0 and trace["true_hit"][max(0, index - 6) : index].any():
                draw.rectangle((505, 119, 647, 151), fill=TEAL)
                text(draw, (517, 128), "VALID HIT", 15, "white", True)
            label = f"Episode {int(trace['episode'])}    /    seed {int(trace['seed'])}"
            if suite == "gust":
                wind = trace["wind"] * (-1 if 160 <= index < 325 else 1)
                label = f"Wind (m/s²)    {wind[0]:+.2f}   {wind[1]:+.2f}   {wind[2]:+.2f}"
            elif suite == "lag":
                label = "Ball & vehicle velocity    +20 ms"
            if index == n:
                label = "TIME LIMIT   /   10 s" if not trace["terminated"][-1] else "TERMINATED"
            draw.rectangle((48, 637, 435, 674), fill=INK)
            text(draw, (60, 648), label, 16, "white", True)
            writer.send(frame.tobytes())
            if preview and index % 4 == 0 and index < 160:
                gif.append(frame.resize((640, 360), Image.Resampling.LANCZOS))
            if index == n and rate == 10:
                for _ in range(10):
                    writer.send(frame.tobytes())
    writer.close()
    if gif:
        gif[0].save(
            path.parent / "preview.gif", save_all=True, append_images=gif[1:], duration=80, loop=0
        )


def play(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suites = SUITES if args.suite == "all" else [args.suite]
    for suite in suites:
        source = Path(args.from_run) / f"{suite}.npz"
        with np.load(source, allow_pickle=False) as data:
            trace = dict(data)
        print(suite, source, flush=True)
        movie(trace, out / f"{suite}.mp4", args.preview and suite == "nominal")
