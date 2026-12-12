"""Paired closed-loop RGB evaluation with an independent MuJoCo pinhole renderer."""

import math
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")
# For the on-board camera, OSMesa worker synchronization dominates drawing.
os.environ.setdefault("LP_NUM_THREADS", "1")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import deploy, task, vision
from . import physics as ph
from . import policy as net


def camera_model(half: np.ndarray) -> mujoco.MjModel:
    """Build a dark scene with a rigid camera and four solid emissive bars."""
    w, h = half
    t = vision.LED_WIDTH / 2
    d = task.WALL_HALF
    fovy = math.degrees(2 * math.atan(vision.HEIGHT / (2 * vision.FOCAL)))
    color = " ".join(map(str, vision.LED_RGB))
    return mujoco.MjModel.from_xml_string(
        f"""
        <mujoco>
          <statistic extent="1"/>
          <visual>
            <global offwidth="{vision.WIDTH}" offheight="{vision.HEIGHT}"/>
            <headlight active="0"/>
            <map znear=".005" zfar="12"/>
          </visual>
          <asset><material name="led" rgba="{color} 1" emission=".98"/></asset>
          <worldbody>
            <body name="camera" mocap="true">
              <camera name="rgb" pos="{vision.OFFSET} 0 0" xyaxes="0 -1 0 0 0 1" fovy="{fovy}"/>
            </body>
            <body name="gate" mocap="true">
              <geom type="box" pos="0 {w + t} 0" size="{d} {t} {h}" material="led"/>
              <geom type="box" pos="0 {-w - t} 0" size="{d} {t} {h}" material="led"/>
              <geom type="box" pos="0 0 {h + t}" size="{d} {w + 2 * t} {t}" material="led"/>
              <geom type="box" pos="0 0 {-h - t}" size="{d} {w + 2 * t} {t}" material="led"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )


def camera_frame(
    renderer: mujoco.Renderer, data: mujoco.MjData, pose: np.ndarray, roll: float
) -> np.ndarray:
    """Capture one RGB frame from (x,y,z,qx,qy,qz,qw), independent of the JAX renderer."""
    model = data.model
    camera = model.body("camera").mocapid[0]
    gate = model.body("gate").mocapid[0]
    data.mocap_pos[camera] = pose[:3]
    data.mocap_quat[camera] = pose[[6, 3, 4, 5]]
    data.mocap_quat[gate] = (math.cos(roll / 2), math.sin(roll / 2), 0, 0)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="rgb")
    return renderer.render()


@jax.jit
def advance(
    params: net.Params,
    x: jax.Array,
    memory: jax.Array,
    prev: jax.Array,
    obs: jax.Array | np.ndarray,
    rp: jax.Array | np.ndarray,
    disturbance: jax.Array,
    command_cap: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run one visual decision and return the new state, memory, command and physics ticks."""
    action, memory = net.visual_step(params, obs, rp, prev, memory)
    if command_cap is not None:
        # Feed the command actually sent to the controller back to the next GRU step.
        action = action.at[:, :2].set(jnp.clip(action[:, :2], -command_cap, command_cap))
    y, ticks = ph.step(x, prev, action, disturbance, rate=net.is_rate(params))
    return y, memory, action, ticks


attitude = jax.jit(ph.angles)
physics_step = jax.jit(ph.step, static_argnames=("rate",))


def fly(
    params: net.Params | list[deploy.RGBPolicy],
    scene: task.Scene,
    record: bool = False,
    blind: bool = False,
    clamp_30: bool = False,
    base_limit: bool = False,
) -> dict[str, jax.Array | np.ndarray]:
    """Fly a batch using MuJoCo RGB and return the trajectory at every physics tick.

    Pass JAX weights or one independent NumPy controller per camera stream.
    Recording also retains states, input frames, roll/pitch and commands at the decision rate.
    Blind evaluation zeros the RGB frames before encoding.
    """
    if clamp_30 and (isinstance(params, list) or net.control_name(params) != "attitude50"):
        raise ValueError("The 30-degree ablation requires a JAX attitude50 actor")
    cap = math.pi / 6 if clamp_30 else None
    if base_limit:
        if isinstance(params, list) or net.control_name(params) not in ("attitude80", "rate10"):
            raise ValueError(
                "The base limit ablation requires a single JAX attitude80 or rate10 actor"
            )
        cap = 6.0 if net.is_rate(params) else math.radians(50)
    half, roll = np.asarray(scene.half), np.asarray(scene.roll)
    if not np.all(half == half[0]):
        raise ValueError("batched rendering requires a shared aperture size")
    model = camera_model(half[0])
    data = mujoco.MjData(model)
    x = scene.initial
    if isinstance(params, list):
        if len(params) != len(x):
            raise ValueError("one NumPy controller is required per camera stream")
        if any(agent.control != params[0].control for agent in params):
            raise ValueError("one batch requires the same controller interface")
        for agent in params:
            agent.reset()
    else:
        memory = net.empty_history(params, len(x))
    prev = jnp.broadcast_to(ph.NEUTRAL, (len(x), 4))
    ticks, images, angles, actions, states = [], [], [], [], [np.asarray(x)]
    with mujoco.Renderer(model, vision.HEIGHT, vision.WIDTH) as renderer:
        for d in scene.disturbances:
            poses = np.asarray(x[:, :7])
            frames = np.stack(
                [camera_frame(renderer, data, p, a) for p, a in zip(poses, roll, strict=True)]
            )
            if blind:
                frames.fill(0)
            rp = np.asarray(attitude(x))
            if isinstance(params, list):
                commands = [
                    agent.predict(img, *angles_in)
                    for agent, img, angles_in in zip(params, frames, rp, strict=True)
                ]
                action = jnp.asarray(np.stack(commands))
                x, path = physics_step(x, prev, action, d, rate=params[0].rate)
                prev = action
            else:
                obs = np.stack([deploy.encode(img, a) for img, a in zip(frames, rp, strict=True)])
                x, memory, prev, path = advance(params, x, memory, prev, obs, rp, d, cap)
            ticks.append(path)
            if record:
                states.append(np.asarray(x))
                images.append(frames)
                angles.append(rp)
                actions.append(np.asarray(prev))
    result = {"ticks": jnp.stack(ticks)}
    if record:
        result.update(
            state=np.stack(states),
            rgb=np.stack(images),
            roll_pitch=np.stack(angles),
            action=np.stack(actions),
        )
    return result
