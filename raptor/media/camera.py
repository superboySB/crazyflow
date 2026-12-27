"""Pose-only MuJoCo close-ups with signed rotor angles and short path histories."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image

from . import Trace

WIDTH, HEIGHT = 608, 304


def build() -> mj.MjModel:
    """Load the Crazyflow CF21B visual meshes and attach four visual revolute joints."""
    xml = Path("assets/drones/cf21B_500.xml")
    root = ET.parse(xml).getroot()
    root.find("compiler").set("meshdir", str(xml.parent.resolve() / "assets"))
    root.append(
        ET.fromstring(f"""
        <visual>
          <global offwidth="{WIDTH}" offheight="{HEIGHT}" fovy="35"/>
          <quality offsamples="4"/>
          <map znear=".0005" zfar="80"/>
          <headlight ambient=".49 .51 .56" diffuse=".46 .46 .46" specular=".08 .08 .08"/>
        </visual>""")
    )
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        type="2d",
        name="tile",
        builtin="checker",
        width="512",
        height="512",
        rgb1=".69 .79 .85",
        rgb2=".62 .74 .81",
        mark="edge",
        markrgb=".92 .98 .99",
    )
    ET.SubElement(
        asset, "material", name="floor", texture="tile", texrepeat="2 2", texuniform="true"
    )
    world = root.find("worldbody")
    world.remove(world.find("body[@name='drone_fused']"))
    asset.remove(asset.find("mesh[@name='cf21B_fused']"))
    drone = world.find("body[@name='drone']")
    for geom in drone.findall("geom[@class='collision']"):
        drone.remove(geom)
    ET.SubElement(drone, "freejoint")
    ET.SubElement(world, "geom", name="tiles", type="plane", size="0 0 .1", material="floor")
    ET.SubElement(
        world,
        "light",
        pos="1 1 4",
        dir="-.2 -.3 -1",
        diffuse=".35 .34 .31",
        specular=".2 .2 .2",
        castshadow="false",
    )
    for prop in drone.findall("body"):
        ET.SubElement(prop, "joint", type="hinge", axis="0 0 1")
        ET.SubElement(prop, "inertial", pos="0 0 0", mass=".0003", diaginertia="2e-8 2e-8 3.9e-8")
        prop.find("geom").attrib.pop("material")
        prop.find("geom").set("rgba", ".46 .85 .09 .63")
        ET.SubElement(
            prop,
            "geom",
            type="cylinder",
            size=".0275 .0002",
            rgba=".57 .85 .20 .16",
            conaffinity="0",
            contype="0",
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def line(scene: mj.MjvScene, path: np.ndarray, color: tuple, radius: float) -> None:
    """Append a continuous tube in world coordinates to an existing scene."""
    for a, b in zip(path[:-1], path[1:], strict=True):
        if np.linalg.norm(b - a) < 1e-6:
            continue
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array(color, dtype=np.float32),
        )
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scene.ngeom += 1


class Camera:
    """A fixed world-axis camera follows the position, leaving attitude visible."""

    def __init__(self) -> None:
        """Initialize one off-screen context shared by all methods."""
        self.model = build()
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, height=HEIGHT, width=WIDTH)
        self.cam = mj.MjvCamera()
        self.cam.type = mj.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation = 115, -31
        self.cam.distance = 0.292

    def close(self) -> None:
        """Release the renderer and its OpenGL context."""
        self.renderer.close()

    def view(self, h: Trace, j: int, k: int, phase: np.ndarray, color: tuple) -> Image.Image:
        """Set the measured pose and phases directly, without integrating physics."""
        q = h.quat[j, k]
        self.data.qpos[:] = np.r_[h.pos[j, k], q[3], q[:3], phase]
        self.model.geom("tiles").pos[2] = min(0, h.target[:, 2].min() - 0.65)
        mj.mj_forward(self.model, self.data)
        self.cam.lookat[:] = h.pos[j, k]
        self.renderer.update_scene(self.data, camera=self.cam)
        scene = self.renderer.scene
        scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
        # Only the reference can extend into the future; do not bridge telemetry gaps.
        step = max(1, round(0.02 / h.dt))
        n = 20 * step
        line(scene, h.targets[j, max(0, k - n) : k + n + 1 : step], (1, 0.46, 0.07, 0.8), 0.0015)
        valid = h.valid[j, max(0, k - n) : k + 1]
        first = max(0, k - n) + np.max(np.where(~valid, np.arange(len(valid)) + 1, 0))
        line(scene, h.pos[j, k : first - 1 if first else None : -step], (*color, 0.9), 0.0017)
        mj.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mj.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.005),
            h.targets[j, k],
            np.eye(3).ravel(),
            np.array([1, 0.46, 0.07, 1], np.float32),
        )
        scene.ngeom += 1
        return Image.fromarray(self.renderer.render())
