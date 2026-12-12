"""Paired closed-loop RGB evaluation with an independent MuJoCo pinhole renderer."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import physics as ph
from . import policy as net
from . import task, vision
from .rollout import rollout


def camera_model(half: np.ndarray, scale: int) -> mujoco.MjModel:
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
            <global offwidth="{vision.WIDTH * scale}" offheight="{vision.HEIGHT * scale}"/>
            <headlight active="0"/>
            <map znear=".005" zfar="12"/>
          </visual>
          <asset><material name="led" rgba="{color} 1" emission=".98"/></asset>
          <worldbody>
            <body name="camera" mocap="true">
              <camera name="rgb" xyaxes="0 -1 0 0 0 1" fovy="{fovy}"/>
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


def camera_rollout(params: tuple, scene: task.Scene, scale: int) -> jax.Array:
    """Fly from MuJoCo RGB, preserving the policy history and Crazyflow dynamics."""

    @jax.jit
    def advance(
        x: jax.Array, memory: jax.Array, prev: jax.Array, rgb: jax.Array, disturbance: jax.Array
    ) -> tuple:
        obs = net.visual_observation(rgb / 255.0, ph.angles(x), prev, memory)
        action = net.command(ph.NEUTRAL, net.mlp(params, obs))
        y, ticks = ph.step(x, prev, action, disturbance)
        return y, obs, action, ticks

    half, roll = np.asarray(scene.half), np.asarray(scene.roll)
    if not np.all(half == half[0]):
        raise ValueError("camera_check expects a common aperture size within each batch")
    model = camera_model(half[0], scale)
    data = mujoco.MjData(model)
    x = scene.initial
    memory = jnp.zeros((len(x), net.RGB_DIM))
    prev = jnp.broadcast_to(ph.NEUTRAL, (len(x), 4))
    history = []
    with mujoco.Renderer(model, vision.HEIGHT * scale, vision.WIDTH * scale) as renderer:
        for disturbance in scene.disturbances:
            poses = np.asarray(x[:, :7])
            frames = np.stack(
                [camera_frame(renderer, data, p, a) for p, a in zip(poses, roll, strict=True)]
            )
            x, memory, prev, ticks = advance(x, memory, prev, frames, disturbance)
            history.append(ticks)
    return jnp.stack(history)


def compare(checkpoint: Path, episodes: int, seed: int, scale: int) -> dict:
    """Evaluate both closed loops from exactly the same initial scenes and disturbances."""
    kind, params = net.load_policy(checkpoint)
    if kind != "rgb":
        raise ValueError("camera comparison requires an RGB policy")
    # Match evaluate.py with --episodes N --batch N.
    scene = task.sample(jax.random.fold_in(jax.random.key(seed), 0), episodes)
    analytic = jax.jit(lambda s: rollout(params, s, "rgb").ticks)(scene)
    camera = camera_rollout(params, scene, scale)
    result = {
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "episodes": episodes,
        "seed": seed,
        "mujoco_version": mujoco.__version__,
        "resolution": [vision.WIDTH * scale, vision.HEIGHT * scale],
    }
    for name, ticks in (("analytic", analytic), ("mujoco", camera)):
        info = task.assess(ticks, scene)
        result[name] = {
            "success": int(info["success"].sum()),
            "collision": int(info["collision"].sum()),
            "invalid": int((~info["valid"]).sum()),
            "successful_indices": np.flatnonzero(np.asarray(info["success"])).tolist(),
        }
    a = set(result["analytic"]["successful_indices"])
    b = set(result["mujoco"]["successful_indices"])
    result["paired"] = {
        "both": len(a & b),
        "analytic_only": len(a - b),
        "mujoco_only": len(b - a),
        "neither": episodes - len(a | b),
    }
    return result


def main() -> None:
    """Run the headless cross-renderer check and optionally save the paired results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=77431)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    result = compare(args.checkpoint, args.episodes, args.seed, args.scale)
    report = json.dumps(result, indent=2)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")


if __name__ == "__main__":
    main()
