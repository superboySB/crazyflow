"""Paired closed-loop RGB evaluation with an independent MuJoCo pinhole renderer."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
# For small 48x36 frames, OSMesa worker synchronization dominates drawing.
os.environ.setdefault("LP_NUM_THREADS", "1")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import physics as ph
from . import policy as net
from . import task, vision
from .compare import SUITES
from .rollout import rollout

Params = tuple | dict[str, jax.Array]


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


@jax.jit
def _advance(
    params: Params,
    x: jax.Array,
    memory: jax.Array,
    prev: jax.Array,
    rgb: jax.Array,
    disturbance: jax.Array,
) -> tuple:
    action, memory = net.visual_step(params, rgb / 255.0, ph.angles(x), prev, memory)
    y, ticks = ph.step(x, prev, action, disturbance)
    return y, memory, action, ticks


@jax.jit
def _analytic(params: Params, scene: task.Scene) -> jax.Array:
    return rollout(params, scene, "rgb").ticks


def camera_rollout(params: Params, scene: task.Scene, scale: int) -> jax.Array:
    """Fly from MuJoCo RGB, preserving the policy history and Crazyflow dynamics."""
    half, roll = np.asarray(scene.half), np.asarray(scene.roll)
    if not np.all(half == half[0]):
        raise ValueError("camera_check expects a common aperture size within each batch")
    model = camera_model(half[0], scale)
    data = mujoco.MjData(model)
    x = scene.initial
    memory = net.empty_history(params, len(x))
    prev = jnp.broadcast_to(ph.NEUTRAL, (len(x), 4))
    history = []
    with mujoco.Renderer(model, vision.HEIGHT * scale, vision.WIDTH * scale) as renderer:
        for disturbance in scene.disturbances:
            poses = np.asarray(x[:, :7])
            frames = np.stack(
                [camera_frame(renderer, data, p, a) for p, a in zip(poses, roll, strict=True)]
            )
            x, memory, prev, ticks = _advance(params, x, memory, prev, frames, disturbance)
            history.append(ticks)
    return jnp.stack(history)


def _load(checkpoint: Path) -> tuple[Params, str]:
    kind, params = net.load_policy(checkpoint)
    if kind != "rgb":
        raise ValueError(f"camera comparison requires an RGB policy, got {checkpoint}")
    return params, hashlib.sha256(checkpoint.read_bytes()).hexdigest()


def _pair(params: Params, digest: str, scene: task.Scene, seed: int, scale: int) -> dict:
    episodes = len(scene.initial)
    analytic = _analytic(params, scene)
    camera = camera_rollout(params, scene, scale)
    result = {
        "sha256": digest,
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


def compare(checkpoint: Path, episodes: int, seed: int, scale: int) -> dict:
    """Evaluate both closed loops from exactly the same initial scenes and disturbances."""
    params, digest = _load(checkpoint)
    # Match evaluate.py with --episodes N --batch N.
    scene = task.sample(jax.random.fold_in(jax.random.key(seed), 0), episodes)
    return _pair(params, digest, scene, seed, scale)


def _changes(base: list[dict], candidate: list[dict], camera: str) -> dict:
    """Identify paired wins and losses, keeping scene indices local to each seed."""
    wins = losses = old = total = 0
    for baseline, trial in zip(base, candidate, strict=True):
        if (baseline["seed"], baseline["episodes"]) != (trial["seed"], trial["episodes"]):
            raise ValueError("Cannot pair different scene banks")
        a, b = (set(r[camera]["successful_indices"]) for r in (baseline, trial))
        wins += len(b - a)
        losses += len(a - b)
        old += len(a)
        total += baseline["episodes"]
    delta = wins - losses
    return {
        "episodes": total,
        "baseline_success": old,
        "success": old + delta,
        "success_pct": 100 * (old + delta) / total,
        "gained": wins,
        "lost": losses,
        "delta_pp": 100 * delta / total,
        "invalid": sum(r[camera]["invalid"] for r in candidate),
    }


def compare_many(
    checkpoints: list[Path],
    seeds: list[int],
    episodes: int,
    scale: int,
    suites: dict[str, tuple[float, float]],
) -> dict:
    """Reuse scenes across policies and pool paired changes per camera and aperture."""
    if not checkpoints or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least one checkpoint and distinct seeds")
    actors = [_load(path) for path in checkpoints]
    runs, summary = [], []
    for suite, (height, domain) in suites.items():
        cases = [[] for _ in actors]
        for seed in seeds:
            key = jax.random.fold_in(jax.random.key(seed), 0)
            scene = task.sample(key, episodes, height=height, domain=domain)
            for i, (params, digest) in enumerate(actors):
                record = _pair(params, digest, scene, seed, scale)
                run = dict(
                    checkpoint=str(checkpoints[i]),
                    suite=suite,
                    height=height,
                    domain=domain,
                    **record,
                )
                cases[i].append(run)
                runs.append(run)
        for path, case in zip(checkpoints, cases, strict=True):
            for camera in ("analytic", "mujoco"):
                summary.append(
                    dict(
                        suite=suite,
                        height=height,
                        domain=domain,
                        camera=camera,
                        baseline=str(checkpoints[0]),
                        checkpoint=str(path),
                        **_changes(cases[0], case, camera),
                    )
                )
    return dict(seeds=seeds, episodes_per_seed=episodes, summary=summary, runs=runs)


def main() -> None:
    """Run headless paired tests, retaining the original single-checkpoint JSON format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        action="extend",
        nargs="+",
        required=True,
        help="RGB policy paths in order, first is the baseline",
    )
    parser.add_argument("--episodes", type=int, default=32, help="Scenes per seed, one batch")
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument("--seed", type=int, default=77431)
    seed_group.add_argument("--seeds", type=int, nargs="+", help="Repeat with distinct seeds")
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--suite", action="store_true", help="Run all four height/domain settings")
    parser.add_argument("--height", type=float, help="Clear aperture height in metres")
    parser.add_argument("--domain", type=float, help="Disturbance multiplier")
    parser.add_argument("--output", type=Path, help="JSON file, plus CSV for grouped runs")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    seeds = args.seeds or [args.seed]
    if len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds):
        parser.error("seeds must be distinct unsigned 32-bit integers")
    custom = args.height is not None or args.domain is not None
    if args.suite and custom:
        parser.error("use either --suite or --height / --domain")
    if args.height is not None and not 0 < args.height < math.inf:
        parser.error("--height must be positive and finite")
    if args.domain is not None and not 0 <= args.domain < math.inf:
        parser.error("--domain must be nonnegative and finite")
    if args.suite or custom or args.seeds or len(args.checkpoint) > 1:
        if args.output and args.output.suffix.lower() == ".csv":
            parser.error("--output must name a JSON file")
        tests = SUITES if args.suite else {"standard": SUITES["standard"]}
        if custom:
            tests = {
                "custom": (args.height or 0.11, args.domain if args.domain is not None else 1.0)
            }
        result = compare_many(args.checkpoint, seeds, args.episodes, args.scale, tests)
    else:
        result = compare(args.checkpoint[0], args.episodes, args.seed, args.scale)
    report = json.dumps(result, indent=2)
    print(
        json.dumps(result["summary"], indent=2) if args.output and "summary" in result else report
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
        if "summary" in result:
            with args.output.with_suffix(".csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=result["summary"][0].keys())
                writer.writeheader()
                writer.writerows(result["summary"])


if __name__ == "__main__":
    main()
