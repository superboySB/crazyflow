"""MuJoCo geometry queries and visualization for a kinematically prescribed YOPO pose."""

from collections import deque
from threading import enumerate as threads

import mujoco as mj
import numpy as np

from .world import ARM, PROP, RADIUS

# Optical axis +X, left +Y, up +Z. Unit forward component deliberately
# retained so mj_multiRay returns axial depth in metres, not slant range.
_V, _U = np.indices((90, 160))
_RAYS = np.stack((np.ones_like(_U), (80 - _U) / 80, (45 - _V) / 80), -1).reshape(-1, 3)
_WIDTH, _HEIGHT = 960, 540


def _xyz(values: np.ndarray) -> str:
    return " ".join(map(str, values))


def _quadrotor() -> str:
    """Build a single mocap body. All visual geometry is excluded from its own camera."""
    span = ARM / np.sqrt(2)
    parts = [
        '<body name="yopo" mocap="true" pos="0 0 1">',
        f'<geom name="envelope" type="sphere" size="{RADIUS}" rgba="0 0 0 0"/>',
        '<geom type="box" size=".105 .053 .032" rgba=".08 .13 .2 1"/>',
        '<geom type="ellipsoid" pos=".008 0 .031" size=".118 .063 .043" rgba=".95 .95 .97 1"/>',
        '<geom type="box" pos=".092 0 .016" size=".03 .04 .024" rgba=".12 .17 .21 1"/>',
        '<geom type="box" pos="-.107 0 .014" size=".004 .044 .012" rgba="1 .19 .06 1"/>',
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * span, sy * span
            color = ".13 .88 .89 1" if sx > 0 else "1 .38 .07 1"
            parts += [
                f'<geom type="capsule" size=".014" fromto="0 0 0 {x} {y} 0" rgba=".11 .16 .21 1"/>',
                f'<geom type="cylinder" pos="{x} {y} .01" size=".025 .023" rgba="{color}"/>',
                f'<geom type="cylinder" pos="{x} {y} .037" size="{PROP} .004" '
                'rgba=".2 .28 .34 .65"/>',
                f'<geom type="sphere" pos="{x} {y} .041" size=".013" rgba=".9 .94 .98 1"/>',
            ]
    parts.append("</body>")
    return "".join(parts)


def _make_model(boxes: np.ndarray, goal: np.ndarray) -> mj.MjModel:
    """Sites mark the goal and trim the towers without adding false ray hits."""
    towers = []
    colors = ("0.22 0.4 0.49", "0.26 0.47 0.54", "0.31 0.54 0.58", "0.23 0.37 0.48")
    for i, box in enumerate(boxes):
        x, y, z, sx, sy, sz = box
        towers.append(
            f'<geom type="box" pos="{_xyz(box[:3])}" size="{_xyz(box[3:])}" '
            f'rgba="{colors[i % 4]} 1"/>'
        )
        if sz >= 0.75:
            band = z - sz + 0.45
            towers.append(
                f'<site type="box" pos="{x} {y} {band}" size="{sx + 0.004} {sy + 0.004} .05" '
                'rgba=".46 .8 .81 1"/>'
            )
    return mj.MjModel.from_xml_string(f"""
    <mujoco model="YOPO | Crazyflow">
      <option gravity="0 0 0"/>
      <visual>
        <global offwidth="{_WIDTH}" offheight="{_HEIGHT}" fovy="54"/>
        <map znear=".0006" zfar="5" fogstart=".35" fogend="1.6" shadowclip=".6"/>
        <rgba fog=".78 .86 .93 1"/>
        <headlight ambient=".54 .58 .62" diffuse=".45 .46 .48" specular=".05 .05 .05"/>
        <quality shadowsize="2048" offsamples="4"/>
      </visual>
      <statistic center="0 0 2" extent="60"/>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1=".22 .44 .71"
                 rgb2=".89 .93 .98" width="128" height="512"/>
        <texture type="2d" name="tile" builtin="checker" mark="edge"
                 rgb1=".77 .8 .83" rgb2=".7 .75 .79" markrgb=".57 .64 .69"
                 width="256" height="256"/>
        <material name="floor" texture="tile" texuniform="true" texrepeat=".25 .25"
                  specular=".05" shininess=".1"/>
      </asset>
      <default><geom contype="0" conaffinity="0"/></default>
      <worldbody>
        <light type="directional" pos="-10 -10 24" dir=".45 .35 -1"
               diffuse=".5 .48 .41" specular=".08 .08 .08"/>
        <geom name="ground" type="plane" size="0 0 1" material="floor"/>
        {"".join(towers)}
        <site type="sphere" pos="{_xyz(goal)}" size=".35" rgba="1 .42 .06 1"/>
        <site type="sphere" pos="{_xyz(goal)}" size=".6" rgba="1 .52 .13 .25"/>
        {_quadrotor()}
      </worldbody>
    </mujoco>
    """)


class Scene:
    """The same MuJoCo scene supplies camera, distances, GUI and offline frames."""

    def __init__(self, boxes: np.ndarray, goal: np.ndarray) -> None:
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 6)
        self.goal = np.asarray(goal, dtype=np.float64).reshape(3)
        if not np.isfinite(boxes).all() or np.any(boxes[:, 3:] <= 0):
            raise ValueError("MuJoCo boxes require finite coordinates and positive half sizes")
        self.model = _make_model(boxes, self.goal)
        self.data = mj.MjData(self.model)
        self._envelope = self.model.geom("envelope").id
        self._body = self.model.body("yopo").id
        self._obstacles = range(self.model.body(0).geomnum[0])
        self._ids = np.empty(len(_RAYS), np.int32)
        self._distances = np.empty(len(_RAYS), np.float64)
        self._viewer = self._renderer = None
        self._threads = []
        self._trail = deque(maxlen=300)
        self.overview = False
        self.update(np.array([0.0, 0.0, 1.0]), np.eye(3))
        self.reset()

    def reset(self) -> None:
        """Clear the trail before the next update on the same map."""
        self._trail.clear()
        self._plan = np.empty((0, 3))
        self._last_depth = None
        self.paused = self.reset_requested = False

    def update(self, pos: np.ndarray, rot: np.ndarray) -> tuple[bool, bool, float]:
        """Set pose. Return center hit, envelope hit, signed center clearance in metres."""
        if not np.isfinite(pos).all() or not np.isfinite(rot).all():
            raise ValueError("Non-finite YOPO pose")
        self.data.mocap_pos[0] = pos
        mj.mju_mat2Quat(self.data.mocap_quat[0], np.asarray(rot, np.float64).reshape(9))
        mj.mj_forward(self.model, self.data)
        # MuJoCo's sphere-plane and sphere-box distances include the probe's
        # radius. Add it back once to get the signed distance of the center.
        distance = np.inf
        for geom in self._obstacles:
            distance = min(
                distance,
                mj.mj_geomDistance(
                    self.model, self.data, self._envelope, geom, max(0.0, distance), None
                ),
            )
        self.clearance = float(distance + RADIUS)
        center = self.data.mocap_pos[0]
        if not self._trail or np.linalg.norm(center - self._trail[-1]) > 0.08:
            self._trail.append(center.copy())
        return self.clearance <= 1e-9, distance <= 1e-9, self.clearance

    def depth(self) -> np.ndarray:
        """Render a 90x160 axial depth image in metres, with 20 m for open sky."""
        rays = _RAYS @ self.data.xmat[self._body].reshape(3, 3).T
        mj.mj_multiRay(
            self.model,
            self.data,
            self.data.mocap_pos[0],
            rays.ravel(),
            None,
            True,
            self._body,
            self._ids,
            self._distances,
            None,
            len(rays),
            35.0,
        )
        meters = np.where(self._ids < 0, 20.0, np.clip(self._distances, 0.0, 20.0))
        self._last_depth = meters.reshape(90, 160).astype(np.float32)
        return self._last_depth

    def set_plan(self, points: np.ndarray) -> None:
        """Replace the selected primitive's world-space trajectory overlay."""
        self._plan = np.asarray(points, dtype=np.float64).reshape(-1, 3)

    def _camera(self, camera: mj.MjvCamera) -> None:
        camera.type = mj.mjtCamera.mjCAMERA_FREE
        if self.overview:
            camera.lookat[:] = (0.0, 0.0, 1.5)
            camera.azimuth, camera.elevation, camera.distance = 0.0, -87.0, 68.0
            return
        pos = self.data.mocap_pos[0]
        heading = self.data.xmat[self._body].reshape(3, 3)[:, 0]
        yaw = np.arctan2(heading[1], heading[0])
        horizontal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        camera.azimuth = np.rad2deg(yaw)
        camera.elevation = -17
        # Keep the chase camera out of walls without affecting measurements.
        back = -horizontal * np.cos(np.deg2rad(17))
        back[2] = np.sin(np.deg2rad(17))
        hit = mj.mj_ray(self.model, self.data, pos, back, None, True, self._body, None)
        offset = 3.0 if hit < 0 else np.clip(hit - 0.16, 0.52, 3.0)
        camera.lookat[:] = pos - back * 0.8
        camera.distance = offset + 0.8

    def _overlay(self, scene: mj.MjvScene) -> None:
        for path, color in (
            (np.asarray(self._trail), (1.0, 0.47, 0.08, 1.0)),
            (self._plan, (0.17, 0.99, 0.64, 1.0)),
        ):
            for a, b in zip(path[:-1], path[1:], strict=True):
                if scene.ngeom >= scene.maxgeom:
                    return
                geom = scene.geoms[scene.ngeom]
                mj.mjv_initGeom(
                    geom,
                    mj.mjtGeom.mjGEOM_CAPSULE,
                    np.zeros(3),
                    np.zeros(3),
                    np.eye(3).ravel(),
                    np.asarray(color, np.float32),
                )
                mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, 0.025, a, b)
                scene.ngeom += 1

    def rgb(self) -> np.ndarray:
        """Render one RGB frame, creating the OpenGL context on first use."""
        if self._renderer is None:
            self._renderer = mj.Renderer(self.model, height=_HEIGHT, width=_WIDTH)
        camera = mj.MjvCamera()
        self._camera(camera)
        self._renderer.update_scene(self.data, camera=camera)
        self._overlay(self._renderer.scene)
        return self._renderer.render()

    @property
    def running(self) -> bool:
        """Whether the passive viewer remains open."""
        return self._viewer is not None and self._viewer.is_running()

    def _on_key(self, key: int) -> None:
        if key == 32:
            self.paused = not self.paused
        elif key in (259, ord("R")):
            self.reset_requested = True
        elif key == ord("C"):
            self.overview = not self.overview

    def show(self) -> None:
        """Open a passive GUI with a separate data buffer for viewer interaction."""
        import mujoco.viewer

        if self.running:
            return
        old = set(threads())
        self._display = mj.MjData(self.model)
        self._viewer = mujoco.viewer.launch_passive(
            self.model,
            self._display,
            key_callback=self._on_key,
            show_left_ui=False,
            show_right_ui=False,
        )
        self._threads = [t for t in threads() if t not in old and t.daemon]
        self.sync()

    def sync(self) -> None:
        """Send the most recent pose and camera image to the open window."""
        viewer = self._viewer
        if not self.running:
            return
        with viewer.lock():
            self._display.mocap_pos[:] = self.data.mocap_pos
            self._display.mocap_quat[:] = self.data.mocap_quat
            mj.mj_forward(self.model, self._display)
            self._camera(viewer.cam)
            viewer.user_scn.ngeom = 0
            self._overlay(viewer.user_scn)
        remaining = np.linalg.norm(self.data.mocap_pos[0] - self.goal)
        status = "PAUSED" if self.paused else "LIVE"
        viewer.set_texts(
            [
                (
                    None,
                    None,
                    f"YOPO   /   {status}\nGoal\nClearance",
                    f"\n{remaining:.2f} m\n{self.clearance:.2f} m",
                ),
                (
                    None,
                    mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                    "Space   Pause      C   Camera      R   Reset",
                    "",
                ),
            ]
        )
        if self._last_depth is not None:
            image = np.uint8(np.clip(255 * (1 - self._last_depth / 20.0), 0, 255))
            image = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
            viewport = viewer.viewport
            area = mj.MjrRect(viewport.width - 336, viewport.height - 196, 320, 180)
            viewer.set_images((area, np.repeat(image[:, :, None], 3, axis=2)))
        viewer.sync()

    def close(self) -> None:
        """Release OpenGL resources, allowing the viewer's daemon thread to exit."""
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            for thread in self._threads:
                thread.join(timeout=5.0)
            self._viewer = None
