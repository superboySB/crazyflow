"""Synchronized MuJoCo replay, orthographic map, and per-flight instrument panel."""

import argparse
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import jax
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import evaluate, measure, plant, task

FPS = 25
INK = "#132f40"
GRAY = "#466373"
TEAL = "#008078"
GOLD = "#b45313"
COOL = "#EDF4F5"
WHITE = "#ffffff"
CORAL = "#b3433e"


def build():
    xml = Path("assets/drones/cf21B_500.xml")
    tree = ET.parse(xml).getroot()
    tree.find("compiler").set("meshdir", str(xml.parent.resolve() / "assets"))
    tree.append(
        ET.fromstring("""<visual>
    <global offwidth="768" offheight="464" fovy="40"/>
    <quality offsamples="2"/>
    <map znear="0.0005" zfar="20"/>
    <headlight ambient=".60 .60 .60" diffuse=".45 .45 .45" specular=".12 .12 .12"/>
    </visual>""")
    )
    asset = tree.find("asset")
    asset.append(
        ET.fromstring("""<texture name="grid" type="2d" builtin="checker" width="256" height="256"
        mark="edge" markrgb=".64 .78 .80" rgb1=".86 .91 .93" rgb2=".94 .96 .98"/>""")
    )
    ET.SubElement(
        asset,
        "material",
        name="floor",
        texture="grid",
        texrepeat="2 2",
        texuniform="true",
        reflectance=".05",
    )
    world = tree.find("worldbody")
    world.remove(world.find("body[@name='drone_fused']"))
    drone = world.find("body[@name='drone']")
    for node in drone.findall("geom[@class='collision']"):
        drone.remove(node)
    ET.SubElement(drone, "freejoint")
    for prop in drone.findall("body"):
        prop.remove(prop.find("geom"))
        ET.SubElement(prop, "geom", type="cylinder", size=".0275 .0012", rgba=".37 .72 .18 .44")
    ET.SubElement(world, "geom", type="plane", size="0 0 .1", material="floor")
    return mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


def trail(scene, points, color, size):
    for a, b in zip(points[:-1], points[1:], strict=True):
        if np.linalg.norm(b - a) < 1.0e-6:
            continue
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array(color, np.float32),
        )
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, size, a, b)
        scene.ngeom += 1


@lru_cache(None)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + name, size)


def label(d, x, y, s, px=17, color=INK, bold=False, anchor="lt"):
    d.text((x, y), s, font=font(px, bold), fill=color, anchor=anchor)


def panel(view, h, k, info):
    im = Image.new("RGB", (1280, 720), WHITE)
    im.paste(Image.fromarray(view), (24, 96))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1280, 76), fill=INK)
    label(d, 25, 17, task.TITLE, 25, WHITE, True)
    label(d, 25, 49, "CRAZYFLOW    /    CF21B    +    MUJOCO", 13, "#9ec9cf", True)
    label(
        d,
        370,
        24,
        info["name"].upper() + "     /     " + info["level"].upper(),
        26,
        "#F7B780",
        True,
    )
    label(d, 1254, 20, info["actor"], 19, WHITE, True, "rt")
    label(
        d,
        1254,
        48,
        f"trial {info['index']}     •     {(k + 1) * task.DT:05.2f} s     /     10.00 s",
        15,
        "#b0d8dd",
        False,
        "rt",
    )
    d.rounded_rectangle((38, 110, 247, 146), 8, fill=INK)
    label(d, 52, 120, "BODY   /   follow camera", 14, WHITE, True)
    d.rounded_rectangle((816, 96, 1256, 560), 15, fill=COOL)
    label(d, 837, 114, "PLAN VIEW", 15, GRAY, True)
    for i, (s, c) in enumerate((("target", GOLD), ("flight", TEAL))):
        x = 1046 + i * 98
        d.line((x, 124, x + 18, 124), c, 4)
        label(d, x + 24, 116, s, 15, c, True)
    ref, actual = h["target"][:, :2], h["pos"][:, :2]
    bounds = np.vstack((ref, actual))
    center = 0.5 * (bounds.min(0) + bounds.max(0))
    size = max(0.65, float(np.ptp(bounds, 0).max()))

    def uv(x):
        return (x - center) * np.array([1.0, -1.0]) * (338 / size) + [1036, 329]

    def poly(p, color, w):
        if len(p) > 1:
            d.line([tuple(x) for x in p], color, width=w)

    origin = uv([0.0, 0.0])
    d.line((849, origin[1], 1223, origin[1]), "#c2d8dd", 1)
    d.line((origin[0], 150, origin[0], 509), "#c2d8dd", 1)
    poly(uv(ref), GOLD, 3)
    poly(uv(actual[: k + 1]), TEAL, 3)
    for p, c in ((ref[k], GOLD), (actual[k], TEAL)):
        u, v = uv(p)
        d.ellipse((u - 7, v - 7, u + 7, v + 7), fill=c, outline=WHITE, width=2)
    label(d, 837, 523, f"xy span    {size:.2f} m", 16, GRAY)
    label(d, 1234, 523, f"z    {h['pos'][k, 2]:.3f} m", 16, INK, True, "rt")
    label(d, 24, 584, "POSITION ERROR", 16, GRAY, True)
    label(d, 206, 584, "learned", 16, TEAL, True)
    label(d, 302, 584, "no forecast" if info["forecast"] else "fixed control", 16, CORAL, True)
    label(d, 791, 584, f"{100 * h['error'][k]:.1f} cm", 20, INK, True, "rt")
    peak = max(0.04, float(max(h["base"].max(), h["error"].max())))
    time = np.linspace(24, 791, len(ref))
    for y in (624, 659, 694):
        d.line((24, y, 791, y), "#d4e2e6", 1)
    for name, c in (("base", CORAL), ("error", TEAL)):
        path = np.stack((time, 694 - 70 * h[name] / peak), -1)
        poly(path[: k + 1], c, 2)
    d.line((time[k], 616, time[k], 698), GRAY, 1)
    label(d, 818, 584, "FULL FLIGHT   /   MEAN ERROR", 15, GRAY, True)
    label(d, 817, 612, f"{h['error'].mean() * 100:.2f} cm", 29, TEAL, True)
    label(
        d,
        1048,
        620,
        ("plain    " if info["forecast"] else "fixed    ") + f"{h['base'].mean() * 100:.2f} cm",
        17,
        CORAL,
        True,
    )
    label(d, 818, 660, f"delay   {info['delay']} ms      mass   {info['mass']:.2f} g", 16, INK)
    label(d, 818, 684, f"wind acceleration peak    {info['wind']:.2f} m/s²", 16, INK)
    return im


def render(path, h, info, preview):
    model = build()
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = 110.0, -38.0
    cam.distance = 0.53
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (1280, 720),
        fps=FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        output_params=["-threads", "3", "-movflags", "+faststart"],
        quality=8,
    )
    writer.send(None)
    gif = []
    skip = round(1 / (task.DT * FPS))
    try:
        with mj.Renderer(model, height=464, width=768) as renderer:
            for frame, k in enumerate(range(skip - 1, task.LENGTH, skip)):
                pos, quat = h["pos"][k], h["quat"][k]
                data.qpos[:] = np.r_[pos, quat[3], quat[:3]]
                mj.mj_forward(model, data)
                cam.lookat[:] = pos
                renderer.update_scene(data, camera=cam)
                trail(
                    renderer.scene,
                    h["target"][max(0, k - 30) : k + 36 : 2],
                    (0.94, 0.43, 0.10, 0.8),
                    0.002,
                )
                trail(
                    renderer.scene,
                    h["pos"][max(0, k - 35) : k + 1 : 2],
                    (0.02, 0.53, 0.51, 0.95),
                    0.0025,
                )
                image = panel(renderer.render(), h, k, info)
                writer.send(image.tobytes())
                if frame == 110:
                    image.save(path.with_suffix(".png"))
                if preview and frame % 3 == 0:
                    gif.append(image.resize((640, 360), Image.Resampling.LANCZOS))
    finally:
        writer.close()
    if gif:
        gif[0].save(
            path.parent / "preview.gif",
            save_all=True,
            append_images=gif[1:],
            duration=120,
            loop=0,
            optimize=True,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actor")
    cli.add_argument("--cases", nargs="+", default=task.VIDEOS)
    cli.add_argument("--compensate-ms", type=int, help="known command delay to compensate")
    cli.add_argument("--seed", type=int, default=86214)
    cli.add_argument("--envs", type=int, default=256)
    cli.add_argument("--model-params", default="config/vehicle.toml")
    cli.add_argument("--controller-params", default="config/controller.toml")
    cli.add_argument("--out", default="outputs/media")
    args = cli.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    actor, method, p = evaluate.get_actor(args.actor)
    model = plant.setup(args.model_params, args.controller_params)
    forecast = args.compensate_ms is not None
    if forecast:
        if args.compensate_ms <= 0 or args.compensate_ms % (2 * task.TICKS):
            raise ValueError("Expected a positive integral number of control periods.")
        ticks = args.compensate_ms // (2 * task.TICKS)
        buffer = max(3, 1 + ticks)
        sim = jax.jit(
            lambda s: measure.fly(model, s, p, method, True, buffer=buffer, predict=ticks)
        )
        baseline = jax.jit(lambda s: measure.fly(model, s, p, method, True, buffer=buffer))
    else:
        sim = jax.jit(lambda s: measure.fly(model, s, p, method, True))
        baseline = jax.jit(lambda s: measure.fly(model, s, None, "ppo", True))
    for i, case in enumerate(args.cases):
        name, level = case.split("-")
        s = evaluate.scenario(evaluate.key_for(args.seed, name), args.envs, name, level)
        if forecast:
            s = s._replace(delay=s.delay * 0 + ticks)
            case = f"{case}-{args.compensate_ms}ms"
        metrics, history = jax.device_get(sim(s))
        ok = np.flatnonzero(metrics["success"][: evaluate.unique(level, name, args.envs)])
        if not len(ok):
            raise ValueError(f"No successful flight in {case}")
        idx = int(ok[np.argsort(metrics["error"][ok])[len(ok) // 2]])
        h = {k: v[:, idx] for k, v in history.items()}
        h["base"] = np.asarray(baseline(s)[1]["error"][:, idx])
        t = np.arange(task.LENGTH)[:, None] * task.DT
        wind = np.asarray(s.bias[idx]) + np.asarray(s.amplitude[idx]) * np.sin(
            np.asarray(s.phase[idx]) + t * [1.3, 2.1, 1.7]
        )
        info = dict(
            name=name,
            level=(level + " + forecast" if forecast else level),
            actor=actor,
            forecast=forecast,
            seed=args.seed,
            n=args.envs,
            index=idx,
            wind=float(np.linalg.norm(wind, axis=1).max()),
            delay=int(s.delay[idx]) * task.TICKS * 2,
            mass=float(1000 * model[0]["mass"] * s.factors[idx, 0]),
            error=float(h["error"].mean()),
            baseline_error=float(h["base"].mean()),
        )
        print(info, flush=True)
        (out / (case + ".json")).write_text(json.dumps(info, indent=2) + "\n")
        render(out / (case + ".mp4"), h, info, i == 0 and not forecast)


if __name__ == "__main__":
    main()
