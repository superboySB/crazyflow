"""Paired MuJoCo evaluation and interactive YOPO inference, without rigid-body dynamics."""

import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from . import model, planner
from .mujoco_scene import Scene
from .world import RADIUS

START = np.array([-25.0, 0.0, 2.0], np.float32)
GOAL = np.array([25.0, 0.0, 2.0], np.float32)
ORIGINAL = Path("assets/yopo/original/epoch50.pth")
DEFAULT = Path("assets/yopo/jax/policy.npz")


def columns(seed):
    """Draw 100 solid columns, conditioning on clear endpoints and an obstructed line."""
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        xy = rng.uniform(-30.0, 30.0, (100, 2))
        half = rng.uniform(0.6, 1.5, (100, 1)) / 2.0
        z = rng.uniform(0.1, 15.0, (100, 1)) / 2.0
        boxes = np.hstack((xy, z, half, half, z))
        gap = np.abs(boxes[:, :3] - np.stack((START, GOAL))[:, None]) - boxes[:, 3:]
        if np.linalg.norm(np.maximum(gap, 0.0), axis=-1).min() < 1.5:
            continue
        # A straight flight to the 5 m arrival boundary must intersect at least one column.
        if np.any(
            (np.abs(xy[:, 1]) < half[:, 0])
            & (z[:, 0] > 1.0)
            & (xy[:, 0] > START[0])
            & (xy[:, 0] < GOAL[0] - 5.0)
        ):
            return boxes
    raise RuntimeError(f"failed to sample map {seed}")


def normalize(x):
    return x / jnp.maximum(jnp.linalg.norm(x), 1e-7)


def attitude(accel, yaw):
    """Align thrust with the flatness reference, solely to orient the camera."""
    up = normalize(accel + jnp.array([0.0, 0.0, 9.81]))
    left = normalize(jnp.cross(up, jnp.array([jnp.cos(yaw), jnp.sin(yaw), 0.0])))
    return jnp.stack((jnp.cross(left, up), left, up), axis=1)


@jax.jit
def plan(weights, depth, state, rotation, yaw):
    """Replan at 33 Hz. Return 100 Hz kinematic samples until the next observation."""
    depth = depth[jnp.arange(96) * 90 // 96]
    depth = jnp.floor(depth * (255.0 / 20.0)) / 255.0
    pos, vel, acc = state
    obs = (jnp.stack((vel, acc, GOAL - pos)) @ rotation).reshape(1, 9)
    output, _ = model.apply(*weights, depth[None, :, :, None], planner.prepare_input(obs))
    end = planner.best(output, pos[None], rotation[None])[0]
    curve = jax.vmap(lambda t: planner.interpolate(state, end, t))
    samples = curve(jnp.arange(1, 5) * 0.01)

    def orient(prev, sample):
        angle, _ = planner.calculate_yaw(sample[1], GOAL - sample[0], prev, 0.01)
        return angle, (angle, attitude(sample[2], angle))

    _, (angles, rotations) = jax.lax.scan(orient, yaw, samples)
    preview = curve(jnp.linspace(0.0, planner.DURATION, 31))[:, 0]
    return samples, rotations, angles, preview


def outcome(hit, arrived):
    return "collision" if hit is not None else "success" if arrived else "timeout"


def digest(data):
    return hashlib.sha256(data).hexdigest()


@contextmanager
def video_stream(path):
    """Let CPython use posix_spawn instead of forking a multithreaded JAX process."""
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x540",
        "-r",
        "25",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE, close_fds=False) as encoder:
        yield encoder.stdin
    if encoder.returncode:
        raise RuntimeError(f"FFmpeg failed for {path}")


def rollout(scene, weights, timeout, gui=False, video=None):
    """Score first contacts independently. Continue after a sphere touch for the centre metric."""
    while True:
        scene.reset()
        state = np.zeros((3, 3), dtype=np.float32)
        state[0] = START
        rotation = np.eye(3, dtype=np.float32)
        yaw = np.float32(0.0)
        center = sphere = None
        minimum = float("inf")
        frame = 0
        trace = []
        restart = False
        for tick in range(100 * timeout + 1):
            now = time.monotonic()
            pos = state[0]
            c, s, clearance = scene.update(pos, rotation)
            minimum = min(minimum, clearance)
            if s and sphere is None:
                sphere = tick / 100
            if c and center is None:
                center = tick / 100
            trace.append(np.concatenate((state.ravel(), rotation.ravel())))
            distance = float(np.linalg.norm(pos - GOAL))
            arrived = distance < 5.0
            if c or arrived or tick == 100 * timeout:
                break
            if tick * 33 >= frame * 100:
                depth = scene.depth()
                if frame == 0:
                    initial = digest(trace[0].tobytes() + depth.tobytes())
                samples, rotations, angles, preview = jax.device_get(
                    plan(weights, depth, state, rotation, yaw)
                )
                scene.set_plan(preview)
                frame += 1
                index = 0
            if video is not None and tick % 4 == 0:
                video.write(scene.rgb().tobytes())
            if gui:
                if tick == 0:
                    scene.show()
                scene.sync()
                while scene.running and scene.paused and not scene.reset_requested:
                    time.sleep(0.02)
                    scene.sync()
                if not scene.running:
                    return None
                if scene.reset_requested:
                    restart = True
                    break
                time.sleep(max(0.0, now + 0.01 - time.monotonic()))
            state, rotation, yaw = samples[index], rotations[index], angles[index]
            index += 1
        if not restart:
            break
    path = np.asarray(trace)
    return dict(
        initial_sha256=initial,
        trace_sha256=digest(path.tobytes()),
        seconds=tick / 100,
        depth_frames=frame,
        distance_to_goal_m=distance,
        min_clearance_m=minimum,
        distance_flown_m=float(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1).sum()),
        first_contact_s=dict(center=center, sphere=sphere),
        center=outcome(center, arrived),
        sphere=outcome(sphere, arrived),
    )


def evaluate_seed(args, policies, seed):
    boxes = columns(seed)
    row = dict(seed=seed, map_sha256=digest(boxes.tobytes()))
    scene = Scene(boxes, GOAL)
    try:
        for name, policy in policies.items():
            output = args.output / f"{name}-{seed}.mp4"
            with video_stream(output) if args.video else nullcontext() as writer:
                result = rollout(scene, policy, args.timeout, args.gui, writer)
            if result is None:
                return None
            row[name] = result
    finally:
        scene.close()
    return row


def episodes(args, policies):
    seeds = range(args.seed, args.seed + args.episodes)
    if args.workers == 1:
        for seed in seeds:
            yield evaluate_seed(args, policies, seed)
    else:
        # Each thread owns a MuJoCo model. JAX parameters are immutable and shared.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            yield from pool.map(lambda seed: evaluate_seed(args, policies, seed), seeds)


def run(args):
    checkpoints = {"policy": args.checkpoint}
    if args.action == "evaluate":
        checkpoints["original"] = ORIGINAL
    policies = {name: model.load(path) for name, path in checkpoints.items()}
    rows = []
    report = dict(
        mujoco=mujoco.__version__,
        models={k: digest(p.read_bytes()) for k, p in checkpoints.items()},
        start=START.tolist(),
        goal=GOAL.tolist(),
        arrival_radius_m=5.0,
        envelope_radius_m=RADIUS,
        timeout_s=args.timeout,
        episodes=args.episodes,
        rows=rows,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for row in episodes(args, policies):
        if row is None:
            return
        for name in policies:
            result = row[name]
            print(
                row["seed"],
                name,
                result["center"],
                result["sphere"],
                f"{result['seconds']:.2f}s, minimum clearance {result['min_clearance_m']:.3f}m",
            )
        if len({row[name]["initial_sha256"] for name in policies}) != 1:
            raise RuntimeError("Initial state or depth differs within a pair")
        if (
            len(set(report["models"].values())) == 1
            and len({row[name]["trace_sha256"] for name in policies}) != 1
        ):
            raise RuntimeError("Same weights produced different trajectories")
        rows.append(row)
        report["summary"] = {
            name: {
                metric: {
                    value: sum(r[name][metric] == value for r in rows)
                    for value in ("success", "collision", "timeout")
                }
                for metric in ("center", "sphere")
            }
            for name in policies
        }
        report["completed"] = len(rows)
        temporary = args.output / "report.json.tmp"
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "report.json")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("play", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.gui = args.action == "play" and not args.headless
    if args.seed < 0 or min(args.episodes, args.timeout, args.workers) < 1:
        parser.error("Require nonnegative seed, positive timeout and positive episodes")
    if args.workers > 1 and (args.video or args.gui):
        parser.error("Use one worker for interactive graphics and video")
    if args.video and not args.headless and args.action == "play":
        parser.error("Use --headless when recording")
    if args.output is None:
        args.output = Path(f"outputs/yopo-{args.action}")
    run(args)
