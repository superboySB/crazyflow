"""Explore closed-loop Crazyflow gap flights with MuJoCo and the recorded RGB stream."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import mujoco
    from PIL import ImageFont

CAMERAS = ("follow", "gate", "overview", "fpv")
PANEL = 320
TIMELINE = 44
MIN_SIZE = (920, 660)
HEIGHT_RANGE = (0.041, 0.090)
BUTTONS = ((16, 110), (116, 208), (214, 304))


def make_model(width: int, height: int) -> mujoco.MjModel:
    """Load the stock Crazyflie visual mesh and add two pose-controlled bodies."""
    import mujoco

    from crazyflow.paths import resource_path
    from zuanfeng.task import BOX
    from zuanfeng.vision import LED_RGB

    path = resource_path("assets/drones/cf21B_500.xml")
    root = ET.parse(path).getroot()
    root.find("compiler").set("meshdir", str(path.parent / "assets"))
    world = root.find("worldbody")
    drone = world.find("body[@name='drone']")
    drone.set("mocap", "true")
    drone.find("geom[@name='col_box']").attrib.update(
        size=" ".join(map(str, np.asarray(BOX))), pos="0 0 0", rgba="1 .32 .14 .48"
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height), fovy="50")
    ET.SubElement(visual, "map", znear=".0005", zfar="40", fogstart="1.5", fogend="4")
    ET.SubElement(visual, "headlight", ambient=".32 .32 .32", diffuse=".7 .7 .7")
    assets = root.find("asset")
    ET.SubElement(
        assets, "material", name="led", rgba=" ".join(map(str, (*LED_RGB, 1))), emission=".8"
    )
    ET.SubElement(
        assets,
        "texture",
        name="tiles",
        type="2d",
        builtin="checker",
        rgb1=".055 .08 .12",
        rgb2=".085 .115 .16",
        width="256",
        height="256",
    )
    ET.SubElement(
        assets, "material", name="floor", texture="tiles", texrepeat="1 1", texuniform="true"
    )
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", type="plane", pos="0 0 -1.5", size="8 8 .1", material="floor")
    gate = ET.SubElement(world, "body", name="gate", mocap="true")
    # A non-zero placeholder prevents the compiler collapsing each editable
    # bar transform into the gate body frame (mjSAMEFRAME_BODY).
    for i in range(4):
        ET.SubElement(
            gate,
            "geom",
            type="box",
            name=f"bar{i}",
            pos=".01 0 0",
            size=".01 .01 .01",
            material="led",
            contype="0",
            conaffinity="0",
        )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def set_gate(model: mujoco.MjModel, data: mujoco.MjData, half: np.ndarray, roll: float) -> None:
    """Set the inner opening exactly, rotating the complete frame about world +X."""
    from zuanfeng.task import WALL_HALF
    from zuanfeng.vision import LED_WIDTH

    w, h = half
    for i, sign in enumerate((-1, 1)):
        side, edge = model.geom(f"bar{i}"), model.geom(f"bar{i + 2}")
        side.pos[:] = (0, sign * (w + LED_WIDTH / 2), 0)
        side.size[:] = (WALL_HALF, LED_WIDTH / 2, h)
        edge.pos[:] = (0, 0, sign * (h + LED_WIDTH / 2))
        edge.size[:] = (WALL_HALF, w + LED_WIDTH, LED_WIDTH / 2)
    data.mocap_quat[model.body("gate").mocapid[0]] = (np.cos(roll / 2), np.sin(roll / 2), 0, 0)


@dataclass
class Replay:
    """A change of scene reruns the actor. Seeking only changes the display index."""

    policy: dict
    seed: int
    height: float
    domain: float
    angle: float | None = None
    offset: tuple[float, float] | None = None
    speed: float = 0.5
    paused: bool = False
    elapsed: float = 0
    path: bool = True
    box: bool = False
    auto: bool = False
    min_roll: float = 0.0
    max_roll: float = 30.0

    def load(self) -> None:
        """Run one new deterministic rollout with the current controls."""
        from zuanfeng.evaluate import replay
        from zuanfeng.vision import HEIGHT, WIDTH

        self.flight = replay(
            self.policy,
            self.seed,
            roll=self.angle,
            min_roll=self.min_roll,
            max_roll=self.max_roll,
            height=self.height,
            domain=self.domain,
            offset=self.offset,
        )
        self.states = np.concatenate((self.flight["state"][:1], self.flight["ticks"]))
        self.last = len(self.states) - 1
        rgb = self.flight["rgb"]
        if rgb.dtype != np.uint8 or rgb.shape[1:] != (HEIGHT, WIDTH, 3):
            raise ValueError("Expected native OV5647 RGB samples")
        self.stride, remainder = divmod(self.last, len(rgb))
        if not self.stride or remainder:
            raise ValueError("Expected an integral number of physics ticks per RGB decision")
        self.dt = float(self.flight["dt"]) / self.stride
        # The simulator scores contacts without applying an impact impulse.
        # Do not show the hypothetical free flight after a frame strike.
        if self.flight["collision"]:
            self.last = int(self.flight["event_tick"])
        # The command at a contact exactly on a decision boundary is never issued.
        self.decisions = (self.last + self.stride - 1) // self.stride
        self.crossing = int(np.argmin(abs(self.states[: self.last + 1, 0])))
        self.elapsed = 0
        self.paused = False

    @property
    def frame(self) -> int:
        """Return a recorded pose index, without synthesizing intermediate states."""
        return min(self.last, int(self.elapsed / self.dt + 1e-6))

    @property
    def decision(self) -> int:
        """Index the most recent camera capture at or before the displayed pose."""
        return min(self.frame // self.stride, self.decisions - 1)

    @property
    def rgb(self) -> np.ndarray:
        """Return the unmodified policy input, including any black frames."""
        return self.flight["rgb"][self.decision]

    def seek(self, frame: int) -> None:
        """Pause on an exact integration tick."""
        self.elapsed = self.dt * int(np.clip(frame, 0, self.last))
        self.paused = True

    def edit(self, key: str) -> None:
        """Edit a single scenario attribute or resample the complete scenario."""
        if key == "R":
            self.seed += 1
            self.angle, self.offset = None, None
        elif key in ("A", "D"):
            delta = -5 if key == "A" else 5
            degrees = np.rad2deg(self.flight["roll"]) + delta
            self.angle = float(np.deg2rad(np.clip(degrees, -90, 90)))
        elif key in ("W", "S"):
            delta = 0.001 if key == "W" else -0.001
            self.height = float(np.clip(self.height + delta, *HEIGHT_RANGE))
        elif key in ("I", "J", "K", "L"):
            y, z = self.flight["state"][0, 1:3]
            y += 0.05 * ((key == "J") - (key == "L"))
            z += 0.05 * ((key == "I") - (key == "K"))
            self.offset = (float(np.clip(y, -0.5, 0.5)), float(np.clip(z, -0.5, 0.5)))
        else:
            raise ValueError("Unknown edit")
        self.load()


@lru_cache
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    import matplotlib
    from PIL import ImageFont

    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf" / family), size)


def _panel(r: Replay, mode: str, height: int, width: int = PANEL) -> np.ndarray:
    from PIL import Image, ImageDraw
    from scipy.spatial.transform import Rotation

    bg, text, muted = "#101923", "#e4eef6", "#99b2c7"
    cyan, amber = "#42e5f8", "#ffb34a"
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    f, k = r.flight, r.frame
    state = r.states[k]
    roll, pitch, _ = Rotation.from_quat(state[3:7]).as_euler("xyz", degrees=True)
    speed = np.linalg.norm(state[7:10])
    gap = np.degrees(f["roll"])
    control = {
        "rate": "Body rates",
        "rate10": "Body rates 10 rad/s",
        "rate-multi": "Body rates / RGB",
        "attitude-multi": "Attitude / RGB",
        "attitude50": "Attitude 50°",
        "attitude80": "Attitude 80°",
        "attitude": "Attitude 30°",
    }[f.get("control", "attitude")]
    w, h = np.rint(2000 * f["half"]).astype(int)
    status, color = ("PAUSED" if r.paused else "REPLAY"), cyan
    if k == r.last:
        if f["success"]:
            status, color = "SUCCESS", "#65e294"
        else:
            status, color = ("COLLISION" if f["collision"] else "MISS"), "#ff725b"

    def label(y: int, line: str, fill: str = muted, size: int = 14, bold: bool = False) -> None:
        draw.text((16, y), line, font=_font(size, bold), fill=fill, anchor="lt")

    # For the recording give the camera the space normally used by the buttons.
    hpx, wpx = r.rgb.shape[:2]
    if width > PANEL:
        from zuanfeng.vision import HFOV_DEG

        label(17, "OV5647    /    ONBOARD RGB", cyan, 19, True)
        label(
            48,
            f"{wpx} × {hpx}     {HFOV_DEG:g}° HFOV     {1 / f['dt']:g} Hz     "
            f"t = {r.decision * f['dt']:.2f} s",
            muted,
            17,
        )
        camera_size = width - 32, (width - 32) * hpx // wpx
        pixels = Image.fromarray(r.rgb).resize(camera_size, Image.Resampling.LANCZOS)
        image.paste(pixels, (16, 82))
        top = 82 + camera_size[1] + 20
        label(top, f"Gate    {w} × {h} mm      {gap:+.1f}°", cyan, 22, True)
        label(top + 38, f"Roll  {roll:+.1f}°       Pitch  {pitch:+.1f}°", text, 19)
        label(top + 70, f"Speed  {speed:.2f} m/s     Domain  {r.domain:g}×", text, 19)
        label(height - 85, f"{control}   /   Seed {r.seed}   /   {r.speed:g}× playback", muted, 17)
        margin = ""
        if k == r.last and np.isfinite(f["margin"]):
            margin = f"    {1000 * f['margin']:+.1f} mm clearance"
        label(height - 48, status + margin, color, 20, True)
        return np.ascontiguousarray(np.asarray(image)[::-1])

    label(17, f"ZUANFENG    /    {status}", color, 17, True)
    label(46, f"Seed {r.seed}   {mode.upper()}   {r.speed:g}x   Auto {'on' if r.auto else 'off'}")
    label(78, f"OV5647 RGB    {wpx} × {hpx}    {r.decision * f['dt']:.2f} s", text, 14, True)
    image.paste(Image.fromarray(r.rgb).resize((288, 216), Image.Resampling.LANCZOS), (16, 101))
    label(337, f"Gate   {w} × {h} mm   {gap:+.1f}°", cyan, 16, True)
    label(366, f"Roll  {roll:+.1f}°      Pitch  {pitch:+.1f}°", text, 15)
    label(393, f"X  {state[0]:+.3f} m     Speed  {speed:.2f} m/s", text, 15)
    gap_info = f"Closest tick {r.crossing}"
    if k >= r.crossing and np.isfinite(f["margin"]):
        gap_info = f"Min gap {1000 * f['margin']:+.1f} mm"
    label(425, f"Domain {r.domain:g}    /    {gap_info}", muted)
    label(
        450, control + ("   /   dashed reference" if r.path else "   /   Paths hidden"), amber, 14
    )
    for (x1, x2), title in zip(
        BUTTONS, ("Resume" if r.paused else "Pause", "Restart", "Random"), strict=True
    ):
        draw.rounded_rectangle((x1, 482, x2, 517), radius=5, fill="#23374c")
        draw.text(((x1 + x2) // 2, 499), title, font=_font(14, True), fill=text, anchor="mm")
    for i, line in enumerate(
        (
            "Space  pause     ← →  step     G  gap",
            "A / D  roll       W / S  gap height",
            "I J K L  start position     N  auto",
            "C  camera     F  follow     B  box",
            "T  paths     – / +  speed     Esc  quit",
        )
    ):
        label(535 + 24 * i, line)
    return np.ascontiguousarray(np.asarray(image)[::-1])


class Viewer:
    """Shared MuJoCo renderer for the GLFW window and offscreen output."""

    def __init__(self, replay: Replay, width: int, height: int, mode: str) -> None:
        """Create the model once per OpenGL context."""
        import mujoco as mj

        self.r, self.mj = replay, mj
        self.model = make_model(width, height)
        self.data = mj.MjData(self.model)
        self.ctx = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_100)
        self.scene = mj.MjvScene(self.model, maxgeom=1024)
        self.camera = mj.MjvCamera()
        self.options = mj.MjvOption()
        self.options.sitegroup[:] = 0
        self.select(mode)

    def select(self, mode: str) -> None:
        """Restore a camera preset."""
        self.mode, self.manual = mode, False
        self.mj.mjv_defaultCamera(self.camera)
        cam = self.camera
        # Keep the front view behind the launch volume throughout the flight.
        self.model.vis.global_.fovy = 17 if mode == "gate" else 50
        if mode == "gate":
            cam.azimuth, cam.elevation, cam.distance = 0, 0, 2.15
        elif mode == "overview":
            pos = self.r.states[: self.r.last + 1, :3]
            cam.lookat[:] = (pos.min(0) + pos.max(0)) / 2
            cam.azimuth, cam.elevation = 64, -25
            cam.distance = max(1.2, 1.15 * np.linalg.norm(np.ptp(pos, axis=0)))
        else:
            cam.azimuth, cam.elevation = 22, -12

    def _trail(self, points: np.ndarray, dashed: bool) -> None:
        mj, scene = self.mj, self.scene
        for i in range(len(points) - 1):
            if dashed and i % 2 or scene.ngeom >= scene.maxgeom:
                continue
            a, b = points[i : i + 2]
            if np.linalg.norm(b - a) < 1e-7:
                continue
            geom = scene.geoms[scene.ngeom]
            color = [0.5, 0.65, 0.95, 0.72] if dashed else [1.0, 0.55, 0.12, 1.0]
            mj.mjv_initGeom(
                geom,
                mj.mjtGeom.mjGEOM_CAPSULE,
                np.zeros(3),
                np.zeros(3),
                np.eye(3).ravel(),
                np.array(color),
            )
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, 0.002 if dashed else 0.003, a, b)
            scene.ngeom += 1

    def draw(self, width: int, height: int, *, movie: bool = False) -> None:
        """Draw a pose, its associated RGB observation and a clickable timeline."""
        r, mj = self.r, self.mj
        k, f = r.frame, r.flight
        set_gate(self.model, self.data, f["half"], f["roll"])
        pos, quat = r.states[k, :3], r.states[k, 3:7]
        drone = self.model.body("drone").mocapid[0]
        self.data.mocap_pos[drone] = pos
        self.data.mocap_quat[drone] = quat[[3, 0, 1, 2]]
        mj.mj_forward(self.model, self.data)
        if self.mode == "follow" and not self.manual:
            self.camera.lookat[:] = pos * 0.67
            self.camera.distance = 0.53 + 0.93 * np.linalg.norm(pos)
        self.options.geomgroup[3] = r.box
        mj.mjv_updateScene(
            self.model,
            self.data,
            self.options,
            None,
            self.camera,
            mj.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        if r.path and self.mode != "fpv":
            self._trail(f["ref"][:, :3], True)
            self._trail(r.states[: k + 1, :3], False)
        panel = min(672, 7 * width // 16, 32 + (height - 302) * 4 // 3) if movie else PANEL
        w, h = width - panel, height - TIMELINE
        rect = mj.MjrRect
        mj.mjr_rectangle(rect(0, 0, w, height), 0.035, 0.06, 0.09, 1)
        if self.mode == "fpv":
            from PIL import Image

            vw, vh = min(w, 4 * h // 3), min(h, 3 * w // 4)
            pixels = Image.fromarray(r.rgb).resize((vw, vh), Image.Resampling.BILINEAR)
            area = rect((w - vw) // 2, TIMELINE + (h - vh) // 2, vw, vh)
            mj.mjr_drawPixels(np.asarray(pixels)[::-1].ravel(), None, area, self.ctx)
        else:
            mj.mjr_render(rect(0, TIMELINE, w, h), self.scene, self.ctx)
        mj.mjr_drawPixels(
            _panel(r, self.mode, height, panel).ravel(), None, rect(w, 0, panel, height), self.ctx
        )
        mj.mjr_rectangle(rect(0, TIMELINE - 7, w, 7), 0.16, 0.24, 0.31, 1)
        mj.mjr_rectangle(rect(0, TIMELINE - 7, w * k // r.last, 7), 0.98, 0.61, 0.18, 1)
        mj.mjr_rectangle(rect(w * r.crossing // r.last - 1, TIMELINE - 9, 2, 9), 0.2, 1, 1, 1)
        mj.mjr_overlay(
            mj.mjtFont.mjFONT_NORMAL,
            mj.mjtGridPos.mjGRID_LEFT,
            rect(8, 0, w, TIMELINE - 7),
            f"  {k * r.dt:.2f} / {r.last * r.dt:.2f} s      Tick {k:02d} / {r.last:02d}     "
            + (
                "Flight path   /   dashed reference"
                if movie
                else "Drag to seek    |    Left orbit     Right pan     Wheel zoom"
            ),
            "",
            self.ctx,
        )


def interactive(r: Replay, width: int, height: int, camera: str, frames: int | None) -> None:
    """Play the flight, regenerating a full rollout for each scene edit."""
    import glfw
    import mujoco as mj

    if not glfw.init():
        raise RuntimeError("GLFW requires a display. Use --headless for offscreen rendering.")
    window = glfw.create_window(width, height, "Zuanfeng  /  Crazyflow", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Could not create an OpenGL window")
    glfw.set_window_size_limits(window, *MIN_SIZE, glfw.DONT_CARE, glfw.DONT_CARE)
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    view = Viewer(r, width, height, camera)
    drag = None
    previous = (0.0, 0.0)

    def key(_window: Any, code: int, _scancode: int, action: int, _mods: int) -> None:
        if action != glfw.PRESS and not (
            action == glfw.REPEAT and code in (glfw.KEY_LEFT, glfw.KEY_RIGHT)
        ):
            return
        if code == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif code == glfw.KEY_SPACE:
            r.paused = not r.paused
        elif code in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            r.seek(r.frame + (1 if code == glfw.KEY_RIGHT else -1))
        elif code == glfw.KEY_G:
            r.seek(r.crossing)
        elif code == glfw.KEY_BACKSPACE:
            r.elapsed, r.paused = 0, False
        elif code == glfw.KEY_C:
            view.select(CAMERAS[(CAMERAS.index(view.mode) + 1) % len(CAMERAS)])
        elif code == glfw.KEY_F:
            view.select("follow")
        elif code == glfw.KEY_T:
            r.path = not r.path
        elif code == glfw.KEY_B:
            r.box = not r.box
        elif code == glfw.KEY_N:
            r.auto = not r.auto
        elif code in (glfw.KEY_EQUAL, glfw.KEY_MINUS):
            r.speed = float(np.clip(r.speed * (2 if code == glfw.KEY_EQUAL else 0.5), 0.125, 4))
        elif glfw.KEY_A <= code <= glfw.KEY_Z and chr(code) in "RADWSIJKL":
            r.edit(chr(code))
            # A fresh trajectory may have created an offscreen sensor context.
            glfw.make_context_current(window)
            view.select(view.mode)

    def cursor(_window: Any, x: float, y: float) -> None:
        nonlocal previous
        w, h = glfw.get_window_size(window)
        fw, _ = glfw.get_framebuffer_size(window)
        if min(w, h) < 1 or fw <= PANEL:
            return
        dx, dy = (x - previous[0]) / h, (y - previous[1]) / h
        previous = (x, y)
        if drag == "seek":
            r.seek(round(r.last * x * fw / w / (fw - PANEL)))
        elif drag is not None:
            action = mj.mjtMouse.mjMOUSE_ROTATE_V if drag == "orbit" else mj.mjtMouse.mjMOUSE_MOVE_V
            mj.mjv_moveCamera(view.model, action, dx, dy, view.camera)
            view.manual = True

    def mouse(_window: Any, button: int, action: int, _mods: int) -> None:
        nonlocal drag, previous
        drag = None
        if action != glfw.PRESS or button not in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
            return
        w, h = glfw.get_window_size(window)
        fw, fh = glfw.get_framebuffer_size(window)
        previous = x, y = glfw.get_cursor_pos(window)
        if min(w, h) < 1:
            return
        panel_x = x * fw / w - (fw - PANEL)
        if panel_x >= 0:
            if button == glfw.MOUSE_BUTTON_LEFT and 482 <= y * fh / h <= 517:
                keys = (glfw.KEY_SPACE, glfw.KEY_BACKSPACE, glfw.KEY_R)
                for (x1, x2), code in zip(BUTTONS, keys, strict=True):
                    if x1 <= panel_x <= x2:
                        key(window, code, 0, glfw.PRESS, 0)
            return
        if (h - y) * fh / h < TIMELINE:
            drag = "seek"
            cursor(window, x, y)
        elif view.mode != "fpv":
            drag = "orbit" if button == glfw.MOUSE_BUTTON_LEFT else "pan"

    def scroll(_window: Any, _x: float, y: float) -> None:
        if view.mode != "fpv":
            mj.mjv_moveCamera(view.model, mj.mjtMouse.mjMOUSE_ZOOM, 0, -0.05 * y, view.camera)
            view.manual = True

    glfw.set_key_callback(window, key)
    glfw.set_mouse_button_callback(window, mouse)
    glfw.set_scroll_callback(window, scroll)
    glfw.set_cursor_pos_callback(window, cursor)
    last = time.monotonic()
    try:
        while not glfw.window_should_close(window) and frames != 0:
            now = time.monotonic()
            width, height = glfw.get_framebuffer_size(window)
            if width > PANEL and height > TIMELINE:
                if not r.paused:
                    r.elapsed += min(now - last, 0.05) * r.speed
                    if r.elapsed >= r.last * r.dt + 0.8 * r.speed:
                        if r.auto:
                            key(window, glfw.KEY_R, 0, glfw.PRESS, 0)
                        else:
                            r.elapsed = 0
                view.draw(width, height)
                glfw.swap_buffers(window)
                if frames is not None:
                    frames -= 1
            else:
                glfw.wait_events_timeout(0.1)
            last = now
            glfw.poll_events()
    finally:
        view.ctx.free()
        glfw.destroy_window(window)
        glfw.terminate()


def _gif(video: Path) -> None:
    """Downsample the synchronized two-view recording for the README."""
    import imageio_ffmpeg

    # Limit palette generation to the scaled preview and avoid noisy dithering
    # on the LED edges. GIF uses 10 ms units, so 12.5 fps is exactly representable.
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-v",
            "error",
            "-i",
            str(video),
            "-filter_complex",
            "fps=12.5,scale=800:-2:flags=lanczos,split[a][b];"
            "[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
            "-loop",
            "0",
            str(video.with_suffix(".gif")),
        ],
        check=True,
    )


def record(
    r: Replay,
    width: int,
    height: int,
    camera: str,
    output: Path,
    episodes: int,
    fps: int = 25,
    at: float | None = None,
) -> None:
    """Capture one PNG or export the viewer, its synchronized RGB and raw samples."""
    import imageio.v2 as iio
    import mujoco as mj

    output.parent.mkdir(parents=True, exist_ok=True)
    context = mj.GLContext(width, height)
    context.make_current()
    view = Viewer(r, width, height, camera)
    mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, view.ctx)

    def capture(frame: int) -> np.ndarray:
        r.elapsed = frame * r.dt
        view.draw(width, height, movie=output.suffix.lower() == ".mp4")
        pixels = np.empty((height, width, 3), np.uint8)
        mj.mjr_readPixels(pixels, None, mj.MjrRect(0, 0, width, height), view.ctx)
        return pixels[::-1]

    try:
        if output.suffix.lower() == ".png":
            tick = r.crossing if at is None else min(round(at / r.dt), r.last)
            iio.imwrite(output, capture(tick))
            print(f"Saved {output}")
            return
        # The two videos share one clock, including the pause on the result.
        # The NPZ contains each sensor exposure only once at the native rate.
        os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
        fpv = output.with_name(output.stem + "-rgb.mp4")
        samples = []
        video_tick, video_to_rgb = [], []
        first = 0
        with (
            iio.get_writer(output, fps=fps, macro_block_size=1, quality=8) as writer,
            iio.get_writer(fpv, fps=fps, macro_block_size=1, quality=9) as sensor,
        ):
            for episode in range(episodes):
                if episode:
                    r.seed += 1
                    r.load()
                    context.make_current()
                    view.select(camera)
                n, f = r.decisions, r.flight
                rp = f["roll_pitch"][:n]
                samples.append(
                    dict(
                        seed=np.full(n, r.seed),
                        decision=np.arange(n),
                        time_s=np.arange(n) * f["dt"],
                        rgb=f["rgb"][:n],
                        roll_pitch=rp,
                        action=f["action"][:n],
                    )
                )
                ticks = np.arange(0, r.last, r.speed / (r.dt * fps))
                ticks = np.floor(ticks + 1e-6).astype(int)
                # Avoid an extra end hold when the floating step is 3 - epsilon.
                for tick in np.r_[ticks[ticks < r.last], r.last]:
                    frame = capture(int(tick))
                    repeat = round(0.6 * fps) if tick == r.last else 1
                    for _ in range(repeat):
                        writer.append_data(frame)
                        sensor.append_data(r.rgb)
                        video_tick.append(tick)
                        video_to_rgb.append(first + r.decision)
                first += n
                outcome = "passed" if f["success"] else "collision" if f["collision"] else "miss"
                print(f"Seed {r.seed}  {outcome}  {n} RGB samples  {f['margin'] * 1000:+.2f} mm")
    finally:
        view.ctx.free()
        context.free()
    raw = fpv.with_suffix(".npz")
    np.savez_compressed(
        raw,
        **{key: np.concatenate([ep[key] for ep in samples]) for key in samples[0]},
        video_to_rgb=video_to_rgb,
        video_tick=video_tick,
        fps=fps,
        speed=r.speed,
        tick_dt=r.dt,
        control=r.flight.get("control", "attitude"),
    )
    _gif(output)
    print(f"Saved {output}, {output.with_suffix('.gif')}, {fpv}, {raw}")


def main() -> None:
    """Run a deterministic checkpoint replay in a window or a file."""
    from zuanfeng.task import HEIGHT

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("assets/policy.npz"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--domain", type=float, default=1.0)
    p.add_argument("--height", type=float, default=HEIGHT, help="Clear height in m (0.041–0.09)")
    p.add_argument(
        "--min-roll", type=float, default=0.0, help="Minimum random absolute gate roll in degrees"
    )
    p.add_argument(
        "--max-roll", type=float, default=30.0, help="Maximum random absolute gate roll in degrees"
    )
    p.add_argument("--roll", type=float, help="Override gate roll in degrees")
    p.add_argument(
        "--offset", type=float, nargs=2, metavar=("Y", "Z"), help="Start offsets in metres"
    )
    p.add_argument("--camera", choices=CAMERAS, default="follow")
    p.add_argument("--speed", type=float, default=0.5, help="Playback rate (0.125 to 4)")
    p.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(1280, 720))
    p.add_argument("--gui-frames", type=int, help="Exit window after this many frames")
    p.add_argument(
        "--record",
        type=Path,
        help="Save .png or .mp4 offscreen. MP4 also exports .gif, -rgb.mp4 and -rgb.npz",
    )
    p.add_argument(
        "--at", type=float, help="PNG timestamp in simulation seconds (default: crossing)"
    )
    p.add_argument("--fps", type=int, choices=(25, 50), default=25, help="MP4 frame rate")
    p.add_argument("--episodes", type=int, default=1, help="Consecutive episode seeds in MP4")
    p.add_argument("--headless", action="store_true", help="Default output is outputs/gap.png")
    args = p.parse_args()
    if not 0 <= args.min_roll <= args.max_roll <= 90:
        p.error("require 0 <= min-roll <= max-roll <= 90 degrees")
    if args.roll is not None and not -90 <= args.roll <= 90:
        p.error("require roll in [-90, 90] degrees")
    if args.headless and args.record is None:
        args.record = Path("outputs/gap.png")
    if args.at is not None and (
        not args.record
        or args.record.suffix.lower() != ".png"
        or not np.isfinite(args.at)
        or args.at < 0
    ):
        p.error("--at requires PNG output and a nonnegative timestamp")
    width, height = args.size
    if width < MIN_SIZE[0] or height < MIN_SIZE[1] or width % 2 or height % 2:
        p.error("--size requires even dimensions of at least 920 x 660")
    if not HEIGHT_RANGE[0] <= args.height <= HEIGHT_RANGE[1]:
        p.error("require height in [0.041, 0.090] m")
    if not np.isfinite(args.domain) or args.domain < 0 or not 0.125 <= args.speed <= 4:
        p.error("require domain >= 0 and speed in [0.125, 4]")
    if args.record and args.record.suffix.lower() not in (".mp4", ".png"):
        p.error("--record accepts a .png or .mp4 file")
    if args.episodes < 1 or (
        args.episodes > 1 and (not args.record or args.record.suffix.lower() != ".mp4")
    ):
        p.error("--episodes must be positive and multiple episodes require an MP4")
    if args.gui_frames is not None and (args.record or args.gui_frames < 1):
        p.error("--gui-frames requires the interactive window and a positive count")
    if args.record:
        os.environ.setdefault("MUJOCO_GL", "osmesa")
    else:
        os.environ["MUJOCO_GL"] = "glfw"

    from zuanfeng.evaluate import load_policy

    r = Replay(
        load_policy(args.checkpoint),
        args.seed,
        args.height,
        args.domain,
        np.deg2rad(args.roll) if args.roll is not None else None,
        args.offset,
        args.speed,
        min_roll=args.min_roll,
        max_roll=args.max_roll,
    )
    r.load()
    if args.record:
        record(r, width, height, args.camera, args.record, args.episodes, args.fps, args.at)
    else:
        interactive(r, width, height, args.camera, args.gui_frames)


if __name__ == "__main__":
    main()
