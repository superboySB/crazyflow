"""Headless MuJoCo replay of recorded Crazyflow poses. No simulator integration here."""

import subprocess
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import evaluate, flight, task

COLORS = ("#72E2F4", "#F9CD70", "#B1A0FF", "#FF5E62")
SUB = "#9FACBE"
TEXT = "#F0F5FA"


def rgba(color, a=1.0):
    return np.array([int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [a], np.float32)


def model(cyl):
    """Build three named copies of the repository's cf21B_500 render mesh."""
    path = Path("assets/drones/cf21B_500.xml")
    scene = ET.parse(path).getroot()
    scene.find("compiler").set("meshdir", str((path.parent / "assets").resolve()))
    vis = ET.SubElement(scene, "visual")
    ET.SubElement(vis, "global", offwidth="800", offheight="720")
    ET.SubElement(vis, "quality", offsamples="4", numslices="96", shadowsize="1024")
    ET.SubElement(
        vis, "headlight", ambient=".55 .55 .55", diffuse=".56 .56 .56", specular=".15 .15 .15"
    )
    world = scene.find("worldbody")
    drone = world.find("body")
    world.clear()
    ET.SubElement(
        world,
        "camera",
        name="field",
        projection="orthographic",
        fovy="2.48",
        pos="0 -2.4 4.53",
        xyaxes="1 0 0 0 .86 .51",
    )
    ET.SubElement(
        world,
        "light",
        pos="-.7 .8 3",
        dir=".15 -.15 -1",
        type="directional",
        diffuse=".33 .33 .33",
        castshadow="false",
    )
    ET.SubElement(world, "geom", type="plane", size="8 8 .02", rgba=".049 .084 .133 1")
    ET.SubElement(world, "geom", type="cylinder", size=".905 .008", rgba=".22 .44 .57 1")
    ET.SubElement(world, "geom", type="cylinder", size=".893 .009", rgba=".085 .16 .224 1")
    for i in range(-4, 5):
        x = i * 0.2
        y = np.sqrt(0.89**2 - x * x)
        for a, b in ((x, y), (y, x)):
            ET.SubElement(
                world,
                "geom",
                type="capsule",
                size=".0016",
                fromto=f"{a} {b} .01 {a if a == x else -a} {-b if a == x else b} .01",
                rgba=".16 .26 .30 1",
            )
    for x, y in cyl:
        if x < 2:
            ET.SubElement(
                world,
                "geom",
                type="cylinder",
                pos=f"{x} {y} .6",
                size=".10 .6",
                rgba=".43 .54 .67 .37",
            )
            for h in (0.018, 1.197):
                ET.SubElement(
                    world,
                    "geom",
                    type="cylinder",
                    pos=f"{x} {y} {h}",
                    size=".10 .003",
                    rgba=".41 .56 .7 .65",
                )
    for i, color in enumerate(COLORS[:3]):
        body = deepcopy(drone)
        body.set("mocap", "true")
        for element in list(body):
            if element.tag in ("camera", "site") or element.get("class") == "collision":
                body.remove(element)
        for element in body.iter():
            if name := element.get("name"):
                element.set("name", f"{name}_{i}")
            if element.get("mesh") in ("prop-guards", "pcb", "propL", "propR", "led-diffuser"):
                element.attrib.pop("material", None)
                element.set("rgba", " ".join(map(str, rgba(color))))
        world.append(body)
    target = ET.SubElement(world, "body", name="target", mocap="true")
    ET.SubElement(target, "geom", type="sphere", size=".05", rgba=".98 .18 .20 1")
    return mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


def segment(scene, a, b, width, color):
    g = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).reshape(-1), color
    )
    mj.mjv_connector(
        g, mj.mjtGeom.mjGEOM_CAPSULE, width, np.array(a, dtype=float), np.array(b, dtype=float)
    )


@lru_cache(maxsize=None)
def font(px, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + name, px)


def hud(view, label, suite, i, track, speed, hidden, first, contact, caught, bad):
    """Overlay only measurements available by the displayed frame."""
    im = Image.new("RGB", (1280, 720), "#101A28")
    im.paste(Image.fromarray(view), (0, 0))
    pen = ImageDraw.Draw(im)

    def put(x, y, text, size, color=TEXT, bold=False):
        pen.text((x, y), text, fill=color, font=font(size, bold))

    def line(y):
        pen.line((832, y, 1248, y), fill="#304359", width=1)

    put(30, 24, "CF21B    /    PURSUIT   03 × 01", 17, "#C2DCEB")
    put(30, 650, "MuJoCo  /  Crazyflow 500 Hz", 16, "#B9CDDF")
    put(630, 650, f"{(i + 1) / 100:4.2f} / 8.00 s", 16)
    pen.rectangle((30, 693, 770, 697), fill="#344C60")
    pen.rectangle((30, 693, 30 + 740 * (i + 1) / 800, 697), fill=COLORS[0])
    if i >= first:
        x = 30 + 740 * (first + 1) / 800
        pen.line((x, 686, x, 704), fill=COLORS[3], width=3)
    put(832, 27, f"FLIGHT LOG   /   {suite.upper()}", 16, SUB)
    put(832, 56, label.replace("_", " ").title(), 40, TEXT, True)
    line(124)
    color = "#78EBC0" if i >= first else COLORS[1]
    status = "CAPTURED" if i >= first else "TRACKING" if not hidden.all() else "OCCLUDED"
    put(832, 146, status, 25, color, True)
    put(832, 190, "FIRST CAPTURE", 16, SUB)
    put(1110, 182, f"{(first + 1) / 100:.2f} s" if i >= first else "   --  ", 27, color)
    line(232)
    put(832, 255, "TEAM", 16, SUB)
    put(963, 255, "ALT / m", 16, SUB)
    put(1082, 255, "m/s", 16, SUB)
    put(1170, 255, "SIGHT", 16, SUB)
    for j, p in enumerate(track[i]):
        y = 289 + 39 * j
        put(833, y, ("CF 01", "CF 02", "CF 03", "PREY")[j], 19, COLORS[j], True)
        put(978, y, f"{p[2]:.2f}", 20)
        put(1076, y, f"{speed[j]:.2f}", 20)
        if j < 3:
            put(1171, y + 1, "HIDE" if hidden[j] else "OPEN", 18, SUB if hidden[j] else COLORS[j])
    line(457)
    put(832, 478, "DISTANCE  /  CLEAR SIGHT ONLY", 16, SUB)
    values = np.linalg.norm(track[i, :3] - track[i, 3], axis=-1)
    for j, value in enumerate(values):
        y = 520 + j * 36
        pen.rectangle((832, y, 1134, y + 7), fill="#304359")
        if not hidden[j]:
            pen.rectangle((832, y, 832 + min(302, 151 * value), y + 7), fill=COLORS[j])
        put(1160, y - 9, f"{value:.2f} m" if not hidden[j] else "    --", 18, COLORS[j])
    pen.line((877, 513, 877, 605), fill=TEXT, width=1)
    put(831, 611, "< 0.30 m", 15)
    put(1083, 611, "IN RANGE" if contact else "", 15, "#78EBC0")
    line(648)
    put(833, 666, f"Catch {caught / 100:4.2f} s", 17)
    put(1048, 666, f"Violations {bad:3d}", 17, COLORS[3] if bad else "#78EBC0")
    return np.asarray(im)


@contextmanager
def encoder(path):
    """Use Popen's posix_spawn path to avoid forking JAX worker threads."""
    args = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-framerate",
        "25",
        "-i",
        "pipe:0",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-threads",
        "4",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE, close_fds=False) as process:
        yield process.stdin
    if process.returncode:
        raise RuntimeError(f"ffmpeg exited with {process.returncode}")


def arena_view(m, data, renderer, track, quat, oc, i):
    """One frame, shared by the single-policy and paired replay."""
    data.mocap_pos[:] = track[i]
    data.mocap_quat[:3] = np.roll(quat[i], 1, -1)
    mj.mj_forward(m, data)
    renderer.update_scene(data, camera="field")
    for a, color in enumerate(COLORS):
        for j in range(max(i - 76, 3), i, 4):
            segment(
                renderer.scene,
                track[j, a],
                track[j + 4, a],
                0.004,
                rgba(color, 0.83 - 0.008 * (i - j)),
            )
        if a < 3 and not oc[i, a] and np.linalg.norm(track[i, a] - track[i, 3]) < 0.30:
            segment(renderer.scene, track[i, a], track[i, 3], 0.005, rgba("#70FFD1"))
    return renderer.render()


def movie(file, label, suite, cyl, trajectory):
    scores, pos, quat, vel, prey, oc, *_ = trajectory
    track = np.concatenate([pos, prey], axis=1)
    prey_v = np.diff(prey, axis=0, prepend=prey[:1]) / task.DT
    speed = np.linalg.norm(np.concatenate([vel, prey_v], axis=1), axis=-1)
    capture = scores.capture
    first = int(np.argmax(capture)) if capture.any() else task.STEPS
    bad = (scores.pair + scores.wall + scores.cylinder > 0) | scores.ground
    print(
        file, "first capture step", first + 1 if first < 800 else None, "violation steps", bad.sum()
    )
    m = model(cyl)
    data = mj.MjData(m)
    thumbnails = []
    with mj.Renderer(m, height=720, width=800) as renderer, encoder(file) as writer:
        for i in range(3, 800, 4):
            view = arena_view(m, data, renderer, track, quat, oc, i)
            frame = hud(
                view,
                label,
                suite,
                i,
                track,
                speed[i],
                oc[i],
                first,
                capture[i],
                capture[: i + 1].sum(),
                bad[: i + 1].sum(),
            )
            writer.write(frame.tobytes())
            if (i - 3) % 16 == 0:
                tile = Image.fromarray(frame[:, :800]).resize((400, 360), Image.Resampling.LANCZOS)
                pen = ImageDraw.Draw(tile)
                pen.rectangle((0, 0, 400, 30), fill="#101A28")
                pen.text((12, 6), label.replace("_", " ").title(), font=font(16, True), fill=TEXT)
                if i >= first:
                    pen.text(
                        (206, 7),
                        f"Captured  {(first + 1) / 100:.2f} s",
                        font=font(15, True),
                        fill="#78EBC0",
                    )
                thumbnails.append(tile)
    return thumbnails


def record(args):
    net, tables, theta = evaluate.load(args.checkpoint)
    n = 4 if args.suite == "nominal" else 512
    if not 0 <= args.index < n // 4:
        raise ValueError(f"Choose a replicate index in [0,{n // 4})")
    scene = evaluate.conditions(args.suite, args.seed, n)

    def run(scene):
        return flight.rollout(
            net, tables, jnp.tile(theta, (n, 1)), scene, vector=args.suite == "vector", record=True
        )

    trajectory = jax.device_get(jax.jit(run)(scene))
    args.output.mkdir(exist_ok=True, parents=True)
    previews = []
    for i, label in enumerate(task.SCENES):
        if args.scene in (label, "all"):
            k = i + 4 * args.index
            selected = jax.tree.map(lambda x: x[:, k], trajectory)
            previews.append(
                movie(
                    args.output / f"{args.suite}-{label}-{args.index}.mp4",
                    label,
                    args.suite,
                    np.asarray(scene.cylinders[k]),
                    selected,
                )
            )
    if len(previews) == 4:
        frames = []
        for four in zip(*previews):
            canvas = Image.new("RGB", (802, 722), "#40526B")
            for j, tile in enumerate(four):
                canvas.paste(tile, ((j % 2) * 402, (j // 2) * 362))
            frames.append(canvas)
        frames[0].save(
            args.output / f"{args.suite}-{args.index}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=160,
            loop=0,
        )
