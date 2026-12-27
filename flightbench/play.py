"""MuJoCo chase view and a registered overhead map of a scored flight."""

import argparse
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, label
from scipy.spatial import cKDTree

from . import maps

WIDTH, HEIGHT = 1440, 900
VIEW = (992, 660)
BG = "#091321"
PANEL = "#112338"
INK = "#ECF5FB"
SOFT = "#9DB7CD"
MINT = "#51E1C1"
GOLD = "#FFC666"
BAD = "#FE805F"
EDGE = "#29435B"


def vec(a):
    return " ".join(f"{x:.6g}" for x in a)


def towers(points, bounds):
    """Compress the 5 cm cloud into columns, merging identical adjacent footprints."""
    bottom = bounds[0]
    mask = points[:, 2] > 0.20
    xyz = np.rint((points[mask] - bottom) / 0.05).astype(np.int32)
    shape = tuple(np.rint((bounds[1, :2] - bottom[:2]) / 0.05).astype(int) + 1)
    low = np.full(shape, 1000, np.int32)
    high = np.zeros(shape, np.int32)
    np.minimum.at(low, tuple(xyz[:, :2].T), xyz[:, 2])
    np.maximum.at(high, tuple(xyz[:, :2].T), xyz[:, 2])
    labels, n = label(high > 0)
    for k in range(1, n + 1):
        cells = np.argwhere(labels == k)
        width = np.ptp(cells, axis=0) + 1
        z1 = low[labels == k].min()
        z2 = high[labels == k].max()
        if max(width) <= 10:
            center = bottom[:2] + 0.05 * cells.mean(0)
            yield (
                "cylinder",
                [*center, bottom[2] + (z2 + z1) * 0.025],
                [0.025 * width.mean(), 0.025 * (1 + z2 - z1)],
            )
            high[labels == k] = 0
    # A vertical run is a rendering proxy only. Scoring always uses the 3D points.
    height = np.rint(high / 4).astype(int)
    base = np.rint(low / 4).astype(int)
    for i, j in np.argwhere(height > 0):
        if height[i, j] == 0:
            continue
        equal = (height == height[i, j]) & (base == base[i, j])
        end = j + 1
        while end < shape[1] and equal[i, end]:
            end += 1
        right = i + 1
        while right < shape[0] and equal[right, j:end].all():
            right += 1
        z1 = bottom[2] + 0.2 * base[i, j] - 0.045
        z2 = bottom[2] + 0.2 * height[i, j] + 0.045
        size = [0.025 * (right - i), 0.025 * (end - j), 0.5 * (z2 - z1)]
        center = [
            bottom[0] + 0.025 * (right + i - 1),
            bottom[1] + 0.025 * (end + j - 1),
            0.5 * (z2 + z1),
        ]
        height[i:right, j:end] = 0
        yield "box", center, size


def scene(points, bounds, gates, dirs, idx):
    xml = Path("assets/drones/cf21B_500.xml")
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", str(xml.parent.resolve() / "assets"))
    root.append(
        ET.fromstring("""<visual>
      <global offwidth="992" offheight="660" fovy="54"/>
      <quality offsamples="2" numslices="20" numstacks="8"/>
      <map znear=".0001" zfar="3" fogstart=".25" fogend=".92"/>
      <rgba fog=".55 .70 .77 1"/>
      <headlight ambient=".58 .58 .58" diffuse=".52 .52 .52" specular=".14 .14 .14"/>
    </visual>""")
    )
    a = root.find("asset")
    a.append(
        ET.fromstring(
            '<texture type="skybox" builtin="gradient" width="128" height="128" '
            'rgb1=".19 .47 .63" rgb2=".87 .94 .97"/>'
        )
    )
    a.append(
        ET.fromstring(
            '<texture type="2d" name="floor" builtin="checker" width="256" height="256" '
            'rgb1=".26 .37 .42" rgb2=".29 .41 .46" mark="edge" '
            'markrgb=".43 .56 .62"/>'
        )
    )
    a.append(
        ET.fromstring(
            '<material name="tiles" texture="floor" texuniform="true" '
            'texrepeat=".5 .5" specular=".05"/>'
        )
    )
    a.find("material[@name='led_top']").set("rgba", ".04 .93 .88 1")
    a.find("material[@name='led_top']").set("emission", "1")
    world = root.find("worldbody")
    world.remove(world.find("body[@name='drone_fused']"))
    body = world.find("body[@name='drone']")
    for node in body.findall("geom[@class='collision']"):
        body.remove(node)
    body.append(ET.fromstring("<freejoint/>"))
    for prop in body.findall("body"):
        prop.remove(prop.find("geom"))
        ET.SubElement(prop, "geom", type="cylinder", size=".0275 .001", rgba=".43 .93 .28 .44")
    ET.SubElement(world, "geom", type="plane", size="30 30 .1", pos="0 0 .196", material="tiles")
    ET.SubElement(
        world, "light", pos="2 2 9", dir="-.4 .25 -1", diffuse=".33 .33 .33", castshadow="false"
    )

    def obj(kind, p, size, color):
        ET.SubElement(
            world,
            "geom",
            type=kind,
            pos=vec(p),
            size=vec(size),
            rgba=color + " 1",
            contype="0",
            conaffinity="0",
        )

    for kind, center, size in towers(points, bounds):
        x, y, z = center
        if kind == "cylinder":
            obj(kind, center, size, ".12 .38 .36" if idx < 3 else ".14 .32 .46")
            for h in np.arange(0.65, z + size[-1], 0.9):
                obj(kind, (x, y, h), (size[0] + 0.003, 0.033), ".86 .72 .38")
        else:
            obj(kind, center, size, ".27 .47 .57" if idx < 6 else ".74 .41 .24")
            for h in np.arange(1.0, z + size[-1], 1.0):
                if h > z - size[-1]:
                    obj(
                        kind,
                        (x, y, h),
                        (size[0] + 0.002, size[1] + 0.002, 0.014),
                        ".58 .76 .80" if idx < 6 else ".98 .72 .50",
                    )
            obj(kind, (x, y, z + size[-1]), (size[0], size[1], 0.016), ".92 .73 .34")
    # Thin visual rings mark scoring gates. They are not new solid obstacles.
    for k, (gate, forward) in enumerate(zip(gates, dirs, strict=True)):
        side = np.array([-forward[1], forward[0], 0.0])
        side /= np.linalg.norm(side)
        up = np.cross(forward, side)
        a = np.linspace(0.0, 2 * np.pi, 29)
        circle = gate + 0.4 * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * up)
        for i in range(28):
            ET.SubElement(
                world,
                "geom",
                name=f"ring{k}_{i}",
                type="capsule",
                fromto=vec(np.r_[circle[i], circle[i + 1]]),
                size=".012",
                rgba=".97 .99 .50 1" if i % 2 else "1 .62 .07 1",
                contype="0",
                conaffinity="0",
            )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@lru_cache(None)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def text(draw, x, y, value, size=18, color=INK, bold=False, anchor="lt"):
    draw.text((x, y), str(value), font=font(size, bold), fill=color, anchor=anchor)


def overhead(points, bounds, gates, launch):
    canvas = Image.new("RGB", (376, 390), PANEL)
    draw = ImageDraw.Draw(canvas)
    center = bounds[:, :2].mean(0)
    scale = 339.0 / np.ptp(bounds[:, :2], axis=0).max()

    def xy(v):
        return (np.asarray(v)[..., :2] - center) * np.array([scale, -scale]) + np.array([188, 195])

    a, b = xy(bounds)
    draw.rectangle((a[0], b[1], b[0], a[1]), fill="#0A1727", outline=EDGE)
    for u in np.arange(-15.0, 17.0, 5):
        if bounds[0, 0] < u < bounds[1, 0]:
            x = xy([u, 0])[0]
            draw.line((x, a[1], x, b[1]), fill="#13273B")
        if bounds[0, 1] < u < bounds[1, 1]:
            y = xy([0, u])[1]
            draw.line((a[0], y, b[0], y), fill="#13273B")
    mask = points[:, 2] > 0.2
    pix = xy(points[mask]).astype(int)
    colors = np.array(canvas)
    colors[pix[:, 1], pix[:, 0]] = [88, 122, 147]
    canvas = Image.fromarray(colors)
    draw = ImageDraw.Draw(canvas)
    for i, point in enumerate(gates):
        x, y = xy(point)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline=GOLD, width=2)
        text(draw, x + 9, y - 12, i + 1, 14, GOLD, True)
    x, y = xy(launch)
    draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=SOFT, width=2)
    draw.line((22, 376, 22 + 5 * scale, 376), fill=SOFT, width=2)
    text(draw, 30 + 5 * scale, 376, "5 m", 13, SOFT, anchor="lm")
    return canvas, xy


def camera(p, heading, tree):
    forward = np.array([np.cos(heading), np.sin(heading), 0.0])
    back = -forward + np.array([0.0, 0.0, 0.77])
    samples = np.arange(0.18, 0.75, 0.055)
    near = tree.query(p + samples[:, None] * back, distance_upper_bound=0.10)[0]
    offset = (
        0.68
        if not np.isfinite(near).any()
        else max(0.24, samples[np.flatnonzero(np.isfinite(near))[0]] - 0.08)
    )
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = p + forward * 0.31 * offset + np.array([0.0, 0.0, 0.022])
    cam.distance = offset * 1.45
    cam.azimuth = np.rad2deg(heading)
    cam.elevation = -29.0
    return cam


def background(name, run, domain, mini, seconds):
    pic = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(pic)
    draw.rounded_rectangle((24, 22, 67, 65), 10, fill=MINT)
    text(draw, 45, 43, "FB", 21, BG, True, "mm")
    text(draw, 85, 20, "FlightBench", 28, INK, True)
    text(draw, 86, 54, "CRAZYFLOW    /    CF21B   500 Hz", 14, SOFT, True)
    text(draw, 425, 34, name.upper().replace("-", "   /   "), 22, INK, True)
    tag = {"lag80": "80 MS DELAY", "lag80pred": "80 MS DELAY + PREDICTION"}.get(
        domain, domain.upper()
    )
    text(draw, 980, 35, tag, 17, GOLD, True, "rt")
    text(draw, 1046, 32, run, 19, MINT, True)
    text(draw, 1412, 33, f"{seconds:.2f} s", 18, SOFT, False, "rt")
    draw.rectangle((1040, 88, 1415, 747), fill=PANEL)
    text(draw, 1062, 108, "TOP VIEW", 16, SOFT, True)
    text(draw, 1394, 108, "GATES", 16, GOLD, True, "rt")
    pic.paste(mini, (1040, 136))
    draw.line((1060, 534, 1395, 534), fill=EDGE)
    for k, caption in enumerate(("SPEED", "ALTITUDE", "SURFACE GAP", "GATES CLEARED")):
        text(draw, 1063, 564 + 45 * k, caption, 15, SOFT, True)
    draw.rounded_rectangle((24, 774, 1415, 875), 12, fill=PANEL)
    text(draw, 48, 800, "SPEED", 15, SOFT, True)
    text(draw, 48, 831, "0 – 8 m/s", 17, INK, True)
    for y in (793, 825, 857):
        draw.line((178, y, 1390, y), fill=EDGE)
    return pic


def write_film(args, idx, bank, trace, status, gate_ticks):
    name = maps.NAMES[idx]
    sid = maps.MAP_ID[idx]
    points = maps.cloud(bank, sid)
    bounds = bank["bounds"][sid]
    gates = bank["gates"][idx, : bank["n_gates"][idx]]
    guide = bank["guide"][idx]
    dirs = guide[np.linalg.norm(guide[:, None, :3] - gates, axis=2).argmin(0), 3:6]
    tree = cKDTree(points)
    p = trace[:, :3]
    vel = trace[:, 7:10]
    speed = np.linalg.norm(vel, axis=1)
    gap = tree.query(p)[0]
    heading = np.unwrap(np.arctan2(vel[:, 1], vel[:, 0]))
    heading[:10] = heading[min(10, len(p) - 1)]
    heading = gaussian_filter1d(heading, 7.0)
    mini, xy = overhead(points, bounds, gates, p[0])
    mapping = xy(p)
    sec = (len(trace) - 1) / 100.0
    plot = np.column_stack((np.linspace(178, 1390, len(p)), 857 - 8 * np.minimum(speed, 8)))
    method, _, seed = args.run.rpartition("_")
    labels = {
        "route": "Route PPO",
        "robust": "Robust PPO",
        "depth": "Depth PPO",
        "vision": "DAgger",
        "imu": "State DAgger",
        "small": "2k PPO",
        "transfer": "Transfer PPO",
        "center": "PPO + center",
        "center_guard": "Center + cap",
        "guard": "Speed cap PPO",
        "bc_imu": "State BC",
        "bc_vision": "BC",
        "vision_rl": "Vision RL",
        "imu_rl": "State RL",
    }
    title = f"{labels.get(method, method)}  /  {seed}" if method else args.run
    title = {"mpc": "Spline + MPC", "fixed5": "Fixed 5 m/s", "bend": "Curvature"}.get(title, title)
    backdrop = background(name, title, args.domain, mini, sec)
    model = scene(points, bounds, gates, dirs, idx)
    rings = [[model.geom(f"ring{k}_{i}").id for i in range(28)] for k in range(len(gates))]
    data = mujoco.MjData(model)
    path = Path(args.out) / f"{args.run}-{args.domain}-{name}.mp4"
    path.parent.mkdir(exist_ok=True, parents=True)
    thumbs = []
    frames = np.unique(np.r_[np.arange(0, len(p), 4), len(p) - 1])
    if args.still is not None:
        if not 0 <= args.still <= 1:
            raise ValueError("Expected still frame fraction in [0,1]")
        frames = [int(round((len(p) - 1) * args.still))]
    with mujoco.Renderer(
        model, height=VIEW[1], width=VIEW[0], max_geom=max(10000, model.ngeom + 100)
    ) as renderer:
        if args.still is None:
            writer = imageio_ffmpeg.write_frames(
                str(path),
                size=(WIDTH, HEIGHT),
                fps=25,
                codec="libx264",
                quality=None,
                macro_block_size=1,
                output_params=[
                    "-crf",
                    "19",
                    "-preset",
                    "medium",
                    "-threads",
                    "3",
                    "-movflags",
                    "+faststart",
                ],
            )
            writer.send(None)
        try:
            for i in frames:
                data.qpos[:3] = p[i]
                data.qpos[3:] = trace[i, [6, 3, 4, 5]]
                # Remove passed markers before the chase camera crosses them.
                for k, ring in enumerate(rings):
                    tick = gate_ticks[k]
                    if 0 < tick <= 5 * i:
                        model.geom_rgba[ring, 3] = max(0.0, 1.0 - (5 * i - tick) / 55.0)
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera(p[i], heading[i], tree))
                pic = backdrop.copy()
                pic.paste(Image.fromarray(renderer.render()), (24, 88))
                draw = ImageDraw.Draw(pic)
                draw.rounded_rectangle((42, 106, 258, 145), 8, fill=BG)
                text(draw, 55, 118, "MuJoCo", 16, MINT, True)
                text(draw, 146, 118, f"{i / 100:5.2f} s", 16, INK, True)
                if i:
                    draw.line(list(map(tuple, mapping[: i + 1] + [1040, 136])), fill=MINT, width=3)
                    draw.line(list(map(tuple, plot[: i + 1])), fill=MINT, width=3)
                x, y = mapping[i] + [1040, 136]
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=MINT, outline=INK, width=2)
                x, y = plot[i]
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=INK)
                active = sum(0 < tick <= 5 * i for tick in gate_ticks)
                for x, y in xy(gates[:active]) + [1040, 136]:
                    draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=MINT, outline=INK)
                for row, v in enumerate(
                    [
                        f"{speed[i]:.2f} m/s",
                        f"{p[i, 2]:.2f} m",
                        f"{gap[i]:.2f} m",
                        f"{active} / {len(gates)}",
                    ]
                ):
                    text(draw, 1395, 560 + 45 * row, v, 22, MINT if row == 3 else INK, True, "rt")
                if i == len(trace) - 1:
                    draw.rounded_rectangle((352, 658, 688, 716), 12, fill=BG)
                    text(
                        draw,
                        520,
                        686,
                        status,
                        24,
                        MINT if status == "COURSE CLEAR" else BAD,
                        True,
                        "mm",
                    )
                if args.still is not None:
                    pic.save(path.with_suffix(".png"))
                else:
                    rgb = np.asarray(pic).tobytes()
                    for _ in range(15 if i == len(trace) - 1 else 1):
                        writer.send(rgb)
                    if args.gif and (i % 16 == 0 or i == len(trace) - 1):
                        thumbs.append(pic.resize((720, 450), Image.Resampling.LANCZOS))
        finally:
            if args.still is None:
                writer.close()
    if thumbs:
        thumbs[0].save(
            path.with_suffix(".gif"),
            save_all=True,
            append_images=thumbs[1:],
            duration=[160] * (len(thumbs) - 1) + [900],
            loop=0,
        )
    print(path.with_suffix(".png") if args.still is not None else path, flush=True)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--scores", default="outputs/test")
    p.add_argument("--run", default="route_11")
    p.add_argument("--domain", default="gust")
    p.add_argument("--cases", nargs="+", choices=maps.NAMES, default=maps.NAMES)
    p.add_argument("--out", default="outputs/movies")
    p.add_argument("--still", type=float, default=None)
    p.add_argument("--gif", action="store_true")
    args = p.parse_args(argv)
    src = Path(args.scores)
    data = json.loads((src / "scores.json").read_text())
    if args.domain not in data["counts"]:
        p.error("Unknown profile. Available groups are " + ", ".join(data["counts"]))
    row = 0
    for domain, n in data["counts"].items():
        if args.domain == domain:
            break
        row += n
    with (
        np.load(args.maps) as bank,
        np.load(src / (args.run + ".npz")) as poses,
        np.load(src / "outcomes.npz") as a,
    ):
        for name in args.cases:
            scene = maps.NAMES.index(name)
            terms = {"success": "COURSE CLEAR", "hit": "COLLISION", "bounds": "OUT OF BOUNDS"}
            status = next(
                (v for k, v in terms.items() if a[f"{args.run}__{k}"][row, scene]), "TIMEOUT"
            )
            ticks = [a[f"{args.run}__gate{i}"][row, scene] for i in range(1, 5)]
            write_film(args, scene, bank, poses[f"{args.domain}_{scene}"], status, ticks)
