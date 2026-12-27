"""Render the measured body poses from an Isaac Lab rollout. MuJoCo has no integration role."""

import argparse
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

PALETTE = (".03 .54 .48", ".89 .36 .08", ".13 .36 .83")
PAPER = "#f2f4f5"
INK = "#122634"
MINT = "#087869"
RUST = "#b34919"
HOOKS = np.array([[0.27, 0.22, 0.06], [0.27, -0.22, 0.06], [-0.27, 0, 0.06]])


def scene():
    xml = """<mujoco><visual><global offwidth="870" offheight="600"/>
    <quality shadowsize="2048"/><map shadowscale="1.5"/>
    <headlight ambient=".52 .52 .52" diffuse=".47 .47 .47"/></visual>
    <asset>
    <texture type="skybox" builtin="gradient" rgb1=".4 .62 .78" rgb2=".86 .92 .95" width="512" height="3072"/>
    <texture name="floor" type="2d" builtin="checker" rgb1=".70 .76 .79" rgb2=".79 .84 .86" width="128" height="128"/>
    <material name="tile" texture="floor" texrepeat="1 1" texuniform="true"/>
    </asset>
    <worldbody>
    <light pos="1 -1 5" dir="-.1 .1 -1" diffuse=".52 .52 .52" specular=".2 .2 .2"/>
    <geom type="plane" pos="0 0 0" size="0 0 .1" material="tile"/>
    <body name="load" mocap="true">
    <geom type="box" size=".274 .224 .070" rgba=".92 .60 .14 1"/>
    <geom type="box" size=".28 .23 .011" pos="0 0 .062" rgba=".16 .22 .27 1"/>
    <geom type="box" size=".046 .215 .012" pos=".21 0 .075" rgba="1 .89 .48 1"/>
    </body>
    <body name="goal" mocap="true">
    <geom type="box" size=".27 .22 .07" rgba=".06 .70 .49 .16"/>"""
    for x in [-1, 1]:
        xml += f'<geom type="capsule" fromto="{0.27 * x} -.22 .07 {0.27 * x} .22 .07" size=".009" rgba="0 .55 .38 .80"/>'
        xml += f'<geom type="capsule" fromto="-.27 {0.22 * x} .07 .27 {0.22 * x} .07" size=".009" rgba="0 .55 .38 .80"/>'
    xml += (
        '<geom type="capsule" fromto=".16 0 .07 .35 0 .07" size=".013" rgba="0 .55 .38 .8"/></body>'
    )
    for i, col in enumerate(PALETTE):
        xml += f'<body name="drone{i}" mocap="true"><geom type="box" size=".067 .052 .028" rgba="{col} 1"/>'
        xml += '<geom type="box" pos=".055 0 .031" size=".012 .04 .006" rgba="1 .98 .76 1"/>'
        for x, y in ((0.081, 0.081), (0.081, -0.081), (-0.081, -0.081), (-0.081, 0.081)):
            xml += (
                f'<geom type="capsule" fromto="0 0 0 {x} {y} 0" size=".013" rgba=".13 .17 .23 1"/>'
            )
            xml += f'<geom type="cylinder" pos="{x} {y} .006" size=".019 .025" rgba="{col} 1"/>'
            xml += f'<geom type="cylinder" pos="{x} {y} .035" size=".076 .003" rgba=".09 .14 .18 .46"/>'
            xml += f'<geom type="sphere" pos="{x} {y} .039" size=".01" rgba=".97 .92 .7 1"/>'
        xml += "</body>"
        xml += f'<body name="line{i}" mocap="true"><geom name="cable{i}" type="cylinder" size=".005 .5" rgba=".13 .18 .23 1"/></body>'
    return mujoco.MjModel.from_xml_string(xml + "</worldbody></mujoco>")


def pose(model, data, key, pos, xyzw):
    i = model.body(key).mocapid[0]
    data.mocap_pos[i] = pos
    data.mocap_quat[i] = np.roll(xyzw, 1)


def place(model, data, row):
    pose(model, data, "load", row[:3], row[3:7])
    h = Rotation.from_quat(row[3:7]).apply(HOOKS) + row[:3]
    drones = row[7:16].reshape(3, 3)
    quats = row[16:].reshape(3, 4)
    for i in range(3):
        pose(model, data, f"drone{i}", drones[i], quats[i])
        tip = drones[i] - Rotation.from_quat(quats[i]).apply([0, 0, 0.03])
        v = tip - h[i]
        model.geom(f"cable{i}").size[1] = 0.5 * np.linalg.norm(v)
        q = np.zeros(4)
        mujoco.mju_quatZ2Vec(q, v.astype(float))
        pose(model, data, f"line{i}", 0.5 * (h[i] + tip), np.roll(q, -1))
    mujoco.mj_forward(model, data)


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def run(args):
    with np.load(args.input, allow_pickle=False) as data:
        i = args.env
        goal = data["goal"][i]
        # Last step can be auto-reset. No frames after the first terminal event.
        n = min(len(data["pose"]), int(data["length"][i])) - 1
        trajectory = data["pose"][:n, i]
        errors = data["error"][:n, i]
    assert n > 4
    model = scene()
    state = mujoco.MjData(model)
    pose(model, state, "goal", goal[:3], goal[3:])
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.azimuth = 116
    cam.elevation = -18
    bounds = np.vstack((trajectory[:, :3], trajectory[:, 7:16].reshape(-1, 3), goal[None, :3]))
    cam.lookat[:] = (bounds.max(0) + bounds.min(0)) * 0.5
    span = np.max(np.linalg.norm(bounds - cam.lookat, axis=-1))
    cam.distance = max(3.8, 2.44 * span)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    writer = imageio_ffmpeg.write_frames(
        str(args.out),
        (1280, 720),
        fps=25,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-threads", "3", "-crf", "19", "-movflags", "+faststart"],
    )
    writer.send(None)
    large = font(32, True)
    label = font(20, True)
    small = font(17)
    big = font(29)
    frames = range(0, n, 4)
    with mujoco.Renderer(model, height=600, width=870) as renderer:
        for t in frames:
            place(model, state, trajectory[t])
            renderer.update_scene(state, camera=cam)
            page = Image.new("RGB", (1280, 720), PAPER)
            page.paste(Image.fromarray(renderer.render()), (20, 90))
            d = ImageDraw.Draw(page)
            d.text((22, 14), "Flycrane    /    Payload positioning", font=large, fill=INK)
            d.text((23, 58), args.caption, font=small, fill=MINT)
            d.text((1252, 25), f"{0.01 * (t + 1):05.2f} s", font=large, anchor="ra", fill=INK)
            d.text((918, 100), "Target pose", font=label, fill=INK)
            d.text((918, 135), "Green frame    /    +X marker", font=small, fill=MINT)
            for k, (title, color, unit, threshold) in enumerate(
                [("Position", MINT, "m", 0.3), ("Attitude", RUST, "rad", 0.4)]
            ):
                y = 194 + 208 * k
                d.text((918, y), title, font=label, fill=INK)
                measurement = f"{errors[t, k]:.3f} {unit}"
                if args.fine and k == 0 and errors[t, k] < 0.01:
                    measurement = f"{1000 * errors[t, k]:.3f} mm"
                d.text((1250, y - 4), measurement, font=big, fill=color, anchor="ra")
                high = max(threshold * 1.6, errors[:, k].max() * 1.05)
                x0 = 918
                y0 = y + 146
                points = [
                    (x0 + int(330 * j / n), int(y0 - 100 * e / high))
                    for j, e in enumerate(errors[: t + 1, k])
                    if j % 4 == 0
                ]
                d.line((x0, y0, 1248, y0), fill="#c6d0d5")
                for x in range(x0, 1245, 9):
                    d.line(
                        (x, y0 - 100 * threshold / high, x + 5, y0 - 100 * threshold / high),
                        fill=INK,
                    )
                if len(points) > 1:
                    d.line(points, fill=color, width=3)
                x, y = points[-1]
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
                d.text((x0, y0 + 9), f"Threshold    {threshold:.1f} {unit}", font=small, fill=INK)
            d.text((918, 632), f"Isaac Lab    /    Trial {i:02d}", font=label, fill=INK)
            d.text((918, 665), "MuJoCo pose replay    /    1×", font=small, fill=INK)
            writer.send(np.asarray(page).tobytes())
            if t == 4 * (len(frames) // 3):
                page.save(args.out.with_suffix(".png"))
    writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--env", type=int, default=0)
    p.add_argument(
        "--fine", action="store_true", help="Show sub-centimeter distances in millimeters."
    )
    p.add_argument("--caption", required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
