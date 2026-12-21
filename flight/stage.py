"""Stage the measured Crazyflie poses against the exact extruded gate in MuJoCo."""

from pathlib import Path
from typing import TYPE_CHECKING, Self
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from zuanfeng import task

if TYPE_CHECKING:
    import mujoco

ROOT = Path(__file__).resolve().parents[1]
PLANE = float(task.WALL_HALF)
H = 544
W = 860


def _numbers(v: np.ndarray | list) -> str:
    return " ".join(f"{x:.10g}" for x in np.asarray(v).ravel())


def _strips(gate: np.ndarray, half: float):
    """Slice both simple and reflex polygons into trapezoids of solid material."""
    y, z = np.asarray(gate, dtype=float).T
    dy, dz = np.roll(y, -1) - y, np.roll(z, -1) - z
    cuts = np.unique(np.r_[-half, y, half])
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        mid = 0.5 * (a + b)
        edges = np.flatnonzero((y > mid) != (np.roll(y, -1) > mid))
        heights = (
            z[edges, None] + (np.array([a, b]) - y[edges, None]) * (dz[edges] / dy[edges])[:, None]
        )
        heights = np.vstack(([-half] * 2, heights[np.argsort(heights.mean(1))], [half] * 2))
        for lower, upper in heights.reshape(-1, 2, 2):
            yield np.array([[a, lower[0]], [b, lower[1]], [b, upper[1]], [a, upper[0]]])


def _wall(gate: np.ndarray, half: float) -> tuple[str, str]:
    vertices, faces = [], []

    def quad(v: np.ndarray) -> None:
        i = len(vertices)
        vertices.extend(v)
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            if np.linalg.norm(np.cross(v[b] - v[a], v[c] - v[a])) > 1e-13:
                faces.append([i + a, i + b, i + c])

    for piece in _strips(gate, half):
        for side in (-1, 1):
            quad(np.column_stack((np.full(4, side * PLANE), piece[::side])))
    edge = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    for contour in (edge, gate[::-1]):
        for i, a in enumerate(contour):
            b = contour[i - 1]
            quad(np.array([[-PLANE, *b], [-PLANE, *a], [PLANE, *a], [PLANE, *b]]))
    return _numbers(vertices), _numbers(faces)


def _model(gate: np.ndarray) -> "mujoco.MjModel":
    import mujoco as mj

    source = ROOT / "assets/drones/cf21B_500.xml"
    xml = ET.parse(source).getroot()
    xml.find("compiler").set("meshdir", str(source.parent / "assets"))
    ET.SubElement(xml, "visual")
    visual = xml.find("visual")
    ET.SubElement(visual, "global", offwidth=str(W), offheight=str(H))
    ET.SubElement(visual, "quality", offsamples="4", shadowsize="2048")
    ET.SubElement(
        visual, "headlight", ambient=".32 .34 .38", diffuse=".43 .43 .43", specular=".16 .16 .16"
    )
    ET.SubElement(visual, "map", znear=".001", zfar="20")
    world = xml.find("worldbody")
    drone = world.find("body")
    drone.set("mocap", "true")
    asset = xml.find("asset")
    for material in asset.findall("material"):
        colors = {
            "green": "1 .43 .015",
            "light-gray": "1 .35 .015",
            "gray": ".13 .20 .23",
            "black": ".028 .042 .055",
            "led_top": "1 .86 .33",
            "led_bot": ".03 .88 .95",
        }
        if material.get("name") in colors:
            material.set("rgba", colors[material.get("name")] + " 1")

    def make(name: str, color: str, emission: float = 0.0, specular: float = 0.1) -> None:
        ET.SubElement(
            asset,
            "material",
            name=name,
            rgba=color + " 1",
            emission=str(emission),
            specular=str(specular),
        )

    make("plaster", ".62 .72 .77")
    make("edge", ".04 .12 .16")
    make("steel", ".14 .24 .29", specular=0.4)
    make("line", ".08 .29 .36")
    make("dark", ".018 .065 .10")
    make("led", ".045 .88 1", 0.7)
    make("orange", "1 .28 .024", 0.4)
    make("white", ".88 .94 1", 0.1)
    make("guard", ".45 .57 .66", 0.26)
    drone.find("geom[@mesh='prop-guards']").set("material", "guard")
    for i in range(4):
        body = drone.find(f"./body[@name='prop{i}']")
        if i in [0, 3]:
            body.find("geom").set("material", "white")
        ET.SubElement(body, "geom", type="cylinder", size=".0047 .0025", material="orange")
    half = max(0.52, np.max(np.abs(gate)) + 0.085)
    vertex, face = _wall(gate, half)
    ET.SubElement(asset, "mesh", name="panel", vertex=vertex, face=face, inertia="shell")
    ET.SubElement(world, "geom", type="mesh", mesh="panel", material="plaster")

    def box(p: list, r: list, m: str) -> None:
        ET.SubElement(world, "geom", type="box", pos=_numbers(p), size=_numbers(r), material=m)

    def rod(a: list, b: list, r: float, m: str) -> None:
        ET.SubElement(
            world, "geom", type="capsule", fromto=_numbers([a, b]), size=str(r), material=m
        )

    for side in (-1, 1):
        for i, a in enumerate(gate):
            b = gate[i - 1]
            if np.linalg.norm(a - b) > 1.0e-7:
                rod([side * PLANE, *a], [side * PLANE, *b], 0.00155, "edge")
                rod([side * (PLANE + 0.001), *a], [side * (PLANE + 0.001), *b], 0.00072, "led")
        # Engraved metric ticks and four sets of stepped corner brackets.
        for q in [-1, 1]:
            for sign in [-1, 1]:
                box(
                    [side * (PLANE + 0.0002), q * 0.406, sign * 0.36],
                    [0.00017, 0.004, 0.043],
                    "steel",
                )
                box(
                    [side * (PLANE + 0.0002), q * 0.36, sign * 0.4],
                    [0.00017, 0.046, 0.004],
                    "steel",
                )
                for i in range(3):
                    box(
                        [side * (PLANE + 0.0003), q * (0.374 - i * 0.016), sign * 0.38],
                        [0.00017, 0.004, 0.006],
                        "orange",
                    )
            for i in range(-7, 8):
                box(
                    [side * (PLANE + 0.0002), q * 0.414, i * 0.04],
                    [0.00017, 0.012 if i % 5 == 0 else 0.005, 0.001],
                    "steel",
                )
        for y in [-half, half]:
            if side == 1:
                box([0, y, -0.43], [0.026, 0.017, 1.07], "edge")
            box([side * 0.026, y, 0], [0.001, 0.006, 0.43], "led")
            for z in [-half, half]:
                if side == 1 and y == half:
                    box([0, 0, z], [0.020, half, 0.009], "steel")
                rod([0, y * 0.935, z * 0.935], [side * 0.01, y * 0.935, z * 0.935], 0.007, "steel")
        # Rear of the hangar is visible through the aperture.
        box([side * 5, 0, 0], [0.025, 7, 5], "dark")
        for y in np.arange(-4, 4, 0.33):
            box([side * 4.96, y, 0], [0.018, 0.02, 2.7], "edge")
        for z in np.arange(-2, 2, 0.5):
            box([side * 4.935, 0, z], [0.009, 5, 0.006], "line")
        for y in (-1, 1):
            box([side * 4.91, y * 0.55, 0], [0.008, 0.004, 1.4], "led")
    box([0, 0, -1.52], [5, 5, 0.02], "edge")
    for y in np.arange(-3.0, 3.0, 0.3):
        box([y, 0, -1.499], [0.002, 4, 0.001], "line")
        box([0, y, -1.499], [4, 0.002, 0.001], "line")
    ET.SubElement(
        world,
        "light",
        pos="-.84 -.68 1.05",
        dir=".84 .68 -1.05",
        type="spot",
        cutoff="30",
        attenuation="1 .12 .065",
        exponent="1",
        castshadow="true",
        diffuse=".83 .74 .61",
        specular=".25 .22 .20",
    )
    ET.SubElement(
        world,
        "light",
        pos=".4 1 2",
        dir="-.5 -.3 -1",
        type="directional",
        castshadow="false",
        diffuse=".32 .37 .42",
        specular=".23 .21 .28",
    )
    body = ET.SubElement(world, "body", name="rig", mocap="true")
    ET.SubElement(body, "camera", name="flight", projection="orthographic", fovy=".55")
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class Stage:
    """Render actual world-space rigid poses, cutting to the far side during the crossing."""

    def __init__(self, scene: dict) -> None:
        """Load the model and integrate recorded motor speeds into blade phases."""
        import mujoco as mj

        self.mj = mj
        self.scene = scene
        self.m = _model(scene["gate"])
        self.data = mj.MjData(self.m)
        self.prop_ids = [self.m.body(f"prop{i}").id for i in range(4)]
        self.renderer = mj.Renderer(self.m, H, W)
        self.phase = (
            np.vstack([np.zeros((1, 4)), np.cumsum(scene["state"][:-1, 13:17], axis=0)])
            * 2
            * np.pi
            / 60
            / 150
            * [1, -1, 1, -1]
        )
        x = scene["state"][:, 0]
        self.cross = int(np.argmin(np.abs(x))) if (x >= 0).any() else len(x)

    def __enter__(self) -> Self:
        """Keep the offscreen renderer open for the episode."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Release the per-scene graphics context."""
        self.renderer.close()

    def frame(self, t: int) -> Image.Image:
        """Show a single measured pose at 150 Hz with an orthographic camera."""
        x = self.scene["state"][t]
        pos = x[:3].astype(float)
        m, d = self.m, self.data
        d.mocap_pos[0] = pos
        d.mocap_quat[0] = x[[6, 3, 4, 5]]
        a = (self.phase[t] + np.pi * np.arange(0.25, 2, 0.5)) * 0.5
        m.body_quat[self.prop_ids, 0] = np.cos(a)
        m.body_quat[self.prop_ids, 3] = np.sin(a)
        # Respect the direction of travel on screen across the reverse angle.
        side = -1 if t <= self.cross else 1
        near = 1 / (1 + (abs(pos[0]) / 0.5) ** 2)
        azimuth = np.deg2rad(28 + 7 * near)
        elevation = np.deg2rad(16 + 7 * near)
        normal = np.array([side * np.cos(azimuth), -np.sin(azimuth), np.tan(elevation)]) * np.cos(
            elevation
        )
        horizontal = np.array([-normal[1], normal[0], 0]) / np.cos(elevation)
        up = np.cross(normal, horizontal)
        basis = np.stack([horizontal, up, normal], axis=1)
        self.mj.mju_mat2Quat(d.mocap_quat[1], basis.ravel())
        gate = np.column_stack((np.zeros(len(self.scene["gate"])), self.scene["gate"]))
        plane = basis[:, :2]
        points = np.vstack((gate @ plane, pos @ plane - 0.11, pos @ plane + 0.11))
        center = 0.5 * (points.min(0) + points.max(0))
        fovy = max(0.335, (np.ptp(points, axis=0) * [H / W, 1]).max() * 1.32)
        d.mocap_pos[1] = plane @ center + normal * 3.2
        m.cam_fovy[0] = fovy
        self.mj.mj_forward(m, d)
        self.renderer.update_scene(d, camera="flight")
        return Image.fromarray(self.renderer.render())
