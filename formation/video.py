"""Headless MuJoCo replay of recorded Crazyflow poses. No simulator integration here."""

import json
import subprocess
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import jax
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import episode, report, task

COLORS = ("#5EE2EF", "#FFCF6F", "#C59DFF", "#95E9A8", "#FE8D9E", "#8AAEFF", "#E4F290")
SUB = "#92A9BD"
TEXT = "#E6F3FB"
RED = "#FF666E"
GREEN = "#6FE0B1"
BLUE = "#172B3E"
GRID = "#2D455C"
CASES = {
    "mixed": ("mixed", 101, "Mixed corridor"),
    "dense": ("dense", 558, "High density"),
    "columns": ("columns", 340, "Static columns"),
    "wind": ("wind", 30, "Wind + randomization"),
    "square": ("square", 7, "Square transfer"),
    "tetragon": ("tetragon", 6, "Five-vehicle transfer"),
    "hexagon": ("hexagon", 54, "Hexagon transfer"),
    "failure": ("mixed", 46, "Contact case"),
}


def rgba(color, a=1.0):
    """Convert a hexadecimal color into a MuJoCo material vector."""
    return np.array([int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [a], np.float32)


def model(columns, n):
    """Construct an offscreen replay model with freely positioned drone bodies."""
    path = Path("assets/drones/cf21B_500.xml")
    scene = ET.parse(path).getroot()
    scene.find("compiler").set("meshdir", str((path.parent / "assets").resolve()))
    vis = ET.SubElement(scene, "visual")
    ET.SubElement(vis, "global", offwidth="900", offheight="540")
    ET.SubElement(vis, "quality", offsamples="3", numslices="56", shadowsize="512")
    ET.SubElement(
        vis, "headlight", ambient=".58 .58 .58", diffuse=".58 .58 .58", specular=".15 .15 .15"
    )
    ET.SubElement(scene, "statistic", center="0 20 1.5", extent="9")
    world = scene.find("worldbody")
    drone = world.find("body")
    world.clear()
    ET.SubElement(
        world,
        "camera",
        name="field",
        projection="orthographic",
        fovy="4.2" if n < 6 else "5.4",
        pos="0 -3.6 7.5",
        xyaxes="1 0 0 0 .85749 .5145",
    )
    ET.SubElement(
        world,
        "light",
        pos="-.7 .8 3",
        dir=".15 -.15 -1",
        type="directional",
        diffuse=".32 .32 .32",
        castshadow="false",
    )

    def geom(kind, size, color, pos):
        ET.SubElement(world, "geom", type=kind, size=size, rgba=color, pos=pos)

    geom("plane", "30 70 .01", ".044 .078 .124 1", "0 20 0")
    for y in range(-6, 54):
        geom("box", "4 .003 .002", ".106 .176 .24 1", f"0 {y} .008")
        for x in (-2.45, 2.45):
            geom("box", ".06 .008 .003", ".32 .56 .62 1", f"{x} {y} .012")
    for x in range(-5, 6):
        geom("box", ".003 40 .002", ".106 .176 .24 1", f"{x} 20 .016")
    for x in (-2.36, 2.36):
        geom("box", ".008 40 .002", ".20 .39 .47 1", f"{x} 20 .022")
    for x in range(-10, 10):
        c = ".26 .73 .53 1" if x % 2 else ".14 .35 .29 1"
        geom("box", ".12 .05 .006", c, f"{(x + 0.5) * 0.24} 40 .04")
    for x, y in columns:
        geom("cylinder", ".15 1.25", ".15 .53 .66 .30", f"{x} {y} 1.25")
        for z in (0.03, 1.5, 2.49):
            geom("cylinder", ".15 .014", ".22 .78 .9 .60", f"{x} {y} {z}")
    for i, color in enumerate(COLORS[:n]):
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
    for i in range(2):
        obj = ET.SubElement(world, "body", name=f"ball{i}", mocap="true")
        ET.SubElement(obj, "geom", type="sphere", size=".15", rgba="1 .10 .16 1")
    return mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))


def segment(scene, a, b, width, color):
    """Insert a capsule overlay into the current rendered scene."""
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
    """Load one cached font face installed by the Docker image."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/" + name, px)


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


def view(m, d, renderer, scene, i):
    """Update all recorded poses and render a moving orthographic view."""
    p = scene["pos"]
    n = p.shape[1]
    d.mocap_pos[:n] = p[i]
    d.mocap_pos[n:] = np.where(scene["air"][i, :, None], scene["ball"][i], -25.0)
    d.mocap_quat[:n] = np.roll(scene["quat"][i], 1, -1)
    m.cam_pos[0, 1] = p[i, :, 1].mean() - 3.35
    mj.mj_forward(m, d)
    renderer.update_scene(d, camera="field")

    def path(a, b, color, width):
        segment(renderer.scene, a, b, width, np.asarray(color))

    ring = [0, 1, 2] if n == 3 else [0, 1, 2, 3] if n <= 5 else [1, 2, 3, 4, 5, 6]
    edges = list(zip(ring, ring[1:] + ring[:1]))
    if n in (5, 7):
        edges.extend((4 if n == 5 else 0, k) for k in ring)
    for head, tail in edges:
        a, b = p[i, head], p[i, tail]
        tint = rgba("#AECEE9", 0.46)
        for step in range(1, 11):
            path(a + (b - a) * (step / 12), a + (b - a) * ((step + 0.48) / 12), tint, 0.005)
    for k in range(n):
        for j in range(max(i - 22, 0), i, 3):
            path(p[j, k], p[min(i, j + 3), k], rgba(COLORS[k], 0.75), 0.010)
        q = p[i, k]
        r = q.copy()
        r[2] = 0.04
        path(q, r, rgba(COLORS[k], 0.30), 0.004)
        c = rgba(COLORS[k], 0.65)
        circle = q + np.array(
            [[0.105 * np.cos(x), 0.105 * np.sin(x), -0.025] for x in np.linspace(0, 2 * np.pi, 19)]
        )
        for a, b in zip(circle[:-1], circle[1:]):
            path(a, b, c, 0.005)
    for k in range(2):
        if scene["air"][i, k]:
            for j in range(max(0, i - 15), i):
                if scene["air"][j, k]:
                    path(scene["ball"][j, k], scene["ball"][j + 1, k], rgba(RED, 0.8), 0.009)
    return renderer.render()


def dashboard(viewport, s, i, title, which):
    """Composite the frame, route overview and time-aligned telemetry."""
    pos = s["pos"]
    n = pos.shape[1]
    im = Image.new("RGB", (1280, 720), "#0C1928")
    im.paste(Image.fromarray(viewport), (0, 50))
    pen = ImageDraw.Draw(im)

    def put(x, y, msg, px=15, color=TEXT, bold=False):
        pen.text((x, y), msg, font=font(px, bold), fill=color)

    pen.rectangle((900, 0, 1280, 720), fill="#112337")
    put(24, 13, "CRAZYFLOW   /   CF21B  500 Hz", 17, COLORS[0], True)
    put(365, 13, title.upper(), 17, TEXT, True)
    put(735, 14, f"{(i + 1) * 0.02:5.2f} / 18.00 s")
    pen.rounded_rectangle((12, 60, 281, 89), radius=5, fill="#0C1928")
    put(21, 66, f"MuJoCo  /  {which}    •    Y ↑", 15, SUB)
    pen.rectangle((0, 47, 899, 49), fill=GRID)
    pen.rectangle((0, 47, i + 1, 49), fill=COLORS[0])

    # Fixed-scale plan, with the whole corridor including the 40 m line.
    def xy(p):
        return 26 + int(850 * (p[1] + 3) / 50), 645 + int(13 * p[0])

    for y in (0, 10, 20, 30, 40):
        x, _ = xy([0, y])
        pen.line((x, 603, x, 686), fill=GREEN if y == 40 else GRID, width=2 if y == 40 else 1)
        put(x - 15, 691, f"{y} m", 13, GREEN if y == 40 else SUB)
    for p in s["columns"]:
        x, y = xy(p)
        pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#648B9D")
    for j in range(n):
        pt = [xy(v) for v in pos[: i + 1 : 3, j]]
        x, y = xy(pos[i, j])
        pen.line(pt + [(x, y)], fill=COLORS[j], width=2)
        pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill=COLORS[j])
    put(929, 23, "FORMATION   /   TELEMETRY", 16, SUB)
    put(929, 53, f"{n:02d}   vehicles", 29, TEXT, True)
    hot = s["flags"][i].any()
    passed = pos[i, :, 1].min() > 40.0
    msg = "CONTACT" if hot else ("CROSSED  40 m" if passed else "IN FLIGHT")
    put(930, 103, msg, 19, RED if hot else GREEN, True)

    def line(y):
        pen.line((929, y, 1250, y), fill=GRID)

    line(146)
    put(930, 164, "LAST VEHICLE", 14, SUB)
    put(1102, 164, "MEAN SPEED", 14, SUB)
    put(930, 188, f"{pos[i, :, 1].min():5.2f} m", 21, TEXT, True)
    put(1102, 188, f"{s['vel'][i, :, 1].mean():4.2f} m/s", 21, TEXT, True)
    line(231)
    put(930, 248, "LIVE DISTANCES", 14, SUB)
    gap = s["gaps"][i]
    for j, label in enumerate(("COLUMN", "BALL", "PAIR")):
        y = 277 + 35 * j
        v = gap[j]
        empty = (j == 0 and len(s["columns"]) == 0) or (j == 1 and not s["air"][i].any())
        put(930, y, label, 14, SUB)
        pen.rectangle((1015, y + 6, 1160, y + 12), fill=GRID)
        if not empty:
            pen.rectangle(
                (1015, y + 6, 1015 + min(145, 145 * v / 1.6), y + 12),
                fill=RED if v < 0.15 else COLORS[j],
            )
        put(1180, y, "    --" if empty else f"{v:4.2f} m", 15)
    line(390)
    put(930, 408, "CLOSEST APPROACH", 14, SUB)
    put(930, 431, f"{s['gaps'][: i + 1].min():.3f} m", 22, RED if hot else GREEN, True)
    put(1100, 438, "limit 0.150 m", 14, SUB)
    line(479)
    put(930, 496, "FORMATION ERROR", 14, SUB)
    put(930, 519, f"{100 * s['slot'][i].mean():5.1f} cm", 22, TEXT, True)
    error = 100 * s["slot"][: i + 1].mean(-1)
    for val in (0, 10, 20):
        y = 630 - int(3.3 * val)
        pen.line((930, y, 1225, y), fill=GRID)
        put(1230, y - 8, str(val), 12, SUB)
    if i:
        pen.line(
            [(930 + k * 295 / 899, 630 - min(75, 3.3 * e)) for k, e in enumerate(error)],
            fill=COLORS[0],
            width=2,
        )
    put(930, 640, "0 s", 12, SUB)
    put(1196, 640, "18 s", 12, SUB)
    line(670)
    put(930, 685, "500 Hz plant   /   50 Hz task", 15, SUB)
    return im


def trajectory(root, tables, suite, index, seed=31, name="full"):
    """Re-simulate one indexed held-out scene and return all 900 physical samples."""
    net, tables, sensor, method, meta = report.load_run(root, name, seed, tables)
    scene = report.test_scene(suite)
    world = task.Scene(*(x[index : index + 1] if x.ndim else x for x in scene))
    shape = report.SUITES[suite][-1]

    @jax.jit
    def record(actor, scene):
        return episode.rollout(
            actor, tables, jax.random.key(0), scene, shape, "video", sensor, method
        )

    metrics, series = jax.device_get(record(net, world))
    data = {k: v[:, 0] for k, v in series.items()}
    data["columns"] = np.asarray(world.columns[0, : report.SUITES[suite][0]])
    return data, dict(
        suite=suite,
        seed=seed,
        method=name,
        index=index,
        step=meta["step"],
        **report.aggregate(metrics),
    )


def make(args, tables):
    """Encode the requested replay cases and their numerical measurements."""
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    results = {}
    for name in args.cases or CASES:
        suite, idx, title = CASES[name]
        data, info = trajectory(args.root, tables, suite, idx)
        results[name] = info
        m = model(data["columns"], data["pos"].shape[1])
        d = mj.MjData(m)
        print(name, info["success"], info["ball_min"], info["column_min"], flush=True)
        preview = []
        with (
            mj.Renderer(m, height=540, width=900) as renderer,
            encoder(folder / f"{name}.mp4") as stream,
        ):
            for i in range(1, 900, 2):
                img = dashboard(view(m, d, renderer, data, i), data, i, title, "MAPPO")
                stream.write(img.tobytes())
                if name in ("mixed", "hexagon") and i % 12 == 1:
                    preview.append(img.resize((768, 432), Image.Resampling.LANCZOS))
        if preview:
            preview[0].save(
                folder / f"{name}.gif",
                save_all=True,
                append_images=preview[1:],
                duration=90,
                loop=0,
            )
    (folder / "videos.json").write_text(json.dumps(results, indent=2) + "\n")
