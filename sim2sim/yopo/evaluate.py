"""Run the YOPO-Simple ROS callbacks on a deterministic simulation clock."""

import argparse
import hashlib
import io
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace as Message

import cv2
import native
import numpy as np
import torch
from generated.planner import YopoNet

SOURCE = "efb91d61e6d0ef4d71f91a836831cbc3537b5a85"
GOAL = np.array([50.0, 0.0, 2.0])
ORIGINAL = Path("assets/yopo/original/epoch50.pth")
JAX = Path("assets/yopo/jax/policy.pth")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def odometry(p, v, q):
    def xyz(values):
        return Message(x=values[0], y=values[1], z=values[2])

    orientation = xyz(q)
    orientation.w = q[3]
    return Message(
        pose=Message(pose=Message(position=xyz(p), orientation=orientation)),
        twist=Message(twist=Message(linear=xyz(v))),
    )


def preview(depth, p, speed, tick, hit):
    image = cv2.applyColorMap(np.uint8(np.clip(depth / 20, 0, 1) * 255), cv2.COLORMAP_TURBO)
    image = cv2.resize(image, (960, 540), interpolation=cv2.INTER_NEAREST)
    image = cv2.copyMakeBorder(image, 0, 64, 0, 0, cv2.BORDER_CONSTANT)
    text = (
        f"{tick / 100:.2f}s   xyz=({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m   "
        f"speed={speed:.2f} m/s   goal={np.linalg.norm(GOAL - p):.1f} m"
    )
    cv2.putText(
        image,
        text,
        (15, 581),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (60, 100, 255) if hit else (230, 250, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.imshow("YOPO-Simple | CUDA depth | Esc to exit", image)
    if cv2.waitKey(1) == 27:
        raise SystemExit(0)


def outcome(arrived, first_hit):
    return "collision" if first_hit is not None else "success" if arrived else "timeout"


@torch.inference_mode()
def rollout(scene, weight, timeout, *, gui=False):
    # Fresh planner, controller, HGDO and motor state for each episode.
    planner = YopoNet(
        dict(
            goal=GOAL,
            plan_from_reference=False,
            use_tensorrt=False,
            pitch_angle_deg=0.0,
            visualize=True,
            verbose=False,
        ),
        weight,
    )
    planner.policy.to(memory_format=torch.channels_last)
    aircraft = native.Aircraft()
    assert aircraft.radius == 0.322
    hits = {"center": None, "sphere": None}
    frame_count = 0
    trace = []
    start = time.monotonic()
    for tick in range(100 * timeout + 1):
        p, v, q = aircraft.state()
        if not (np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(q).all()):
            raise RuntimeError("non-finite aircraft state")
        planner.callback_odometry(odometry(p, v, q))
        center, sphere = scene.contact(p, aircraft.radius)
        if center and not sphere:
            raise RuntimeError("native voxel hit was missed by the bounding sphere")
        for name, value in (("center", center), ("sphere", sphere)):
            if value and hits[name] is None:
                hits[name] = tick / 100
        trace.append([*p, *v, *q])
        if tick == 0:
            first_depth = scene.depth(p, q)
            initial = sha256(np.array(trace[0]).tobytes() + first_depth.tobytes())

        # Keep going after a sphere touch. The native centre metric is measured
        # independently until the first centre hit, arrival or time limit.
        if center or planner.arrive or tick == 100 * timeout:
            break
        if tick * 33 >= frame_count * 100:
            depth = scene.depth(p, q) if tick else first_depth
            planner.callback_depth(
                Message(
                    encoding="32FC1", data=depth.data, height=depth.shape[0], width=depth.shape[1]
                )
            )
            frame_count += 1
            if gui:
                preview(depth, p, np.linalg.norm(v), tick, hits["sphere"] is not None)
                time.sleep(max(0, start + tick / 100 - time.monotonic()))
        if tick % 2 == 0:
            planner.control_pub(None)
            aircraft.control(planner.desire_acc, planner.last_yaw)
        aircraft.advance()

    path = np.array(trace, dtype="<f8")
    result = {
        "initial_sha256": initial,
        "trace_sha256": sha256(path.tobytes()),
        "seconds": tick / 100,
        "depth_frames": frame_count,
        "distance_to_goal_m": float(np.linalg.norm(p - GOAL)),
        "distance_flown_m": float(np.linalg.norm(np.diff(path[:, :3], axis=0), axis=1).sum()),
        "first_contact_s": hits,
        **{key: outcome(planner.arrive, hit) for key, hit in hits.items()},
    }
    return result, path


def straight_line(scene):
    """How often would the unsteered 45 m centreline intersect obstacles?"""
    center, sphere = False, False
    for x in np.linspace(0, 45, 901):
        c, s = scene.contact([x, 0, 2], 0.322)
        center |= c
        sphere |= s
        if center and sphere:
            break
    return {"center": center, "sphere": sphere}


def summary(rows, models):
    return {
        name: {
            metric: {
                value: sum(row[name][metric] == value for row in rows)
                for value in ("success", "collision", "timeout")
            }
            for metric in ("center", "sphere")
        }
        for name in models
    }


@lru_cache(maxsize=2)
def read_weights(path, expected_hash):
    data = path.read_bytes()
    if sha256(data) != expected_hash:
        raise ValueError(f"weights changed while evaluating {path}")
    return data


def episode(seed, *, args, models, hashes):
    scene = native.Scene(seed, args.maze_type)
    row = {"seed": seed, "map_sha256": scene.digest, "straight_line_hit": straight_line(scene)}
    for name, path in models.items():
        weight = io.BytesIO(read_weights(path, hashes[name]))
        result, trace = rollout(scene, weight, args.timeout, gui=args.gui)
        row[name] = result
        if args.save_traces:
            np.save(args.output / f"{seed}-{name}.npy", trace)
    if len({row[name]["initial_sha256"] for name in models}) != 1:
        raise RuntimeError("different initial odometry or initial depth within pair")
    if len(set(hashes.values())) == 1 and len({row[name]["trace_sha256"] for name in models}) != 1:
        raise RuntimeError("identical checkpoints produced different flight traces")
    return row


def configure():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["compare", "play"])
    parser.add_argument("--policy", type=Path, default=JAX)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="independent processes on one GPU")
    parser.add_argument(
        "--maze-type",
        type=int,
        choices=(1, 2, 5, 7),
        default=5,
        help="1 Perlin, 2 columns, 5 forest, 7 walls",
    )
    parser.add_argument("--timeout", type=int, default=25, help="simulated seconds")
    parser.add_argument("--output", type=Path, default=Path("outputs/yopo-sim2sim"))
    parser.add_argument("--gui", action="store_true")
    parser.add_argument(
        "--save-traces", action="store_true", help="save xyz, velocity, q_xyzw at 100 Hz"
    )
    args = parser.parse_args()
    if args.episodes < 1 or args.timeout < 1 or args.seed < 0 or args.seed + args.episodes > 2**31:
        parser.error("need positive episodes and timeout, and seeds in [0, 2^31)")
    if args.workers < 1 or (args.gui and args.workers != 1):
        parser.error("workers must be positive, use --workers 1 for GUI")
    if not args.output.resolve().is_relative_to(Path("/work/outputs")):
        parser.error("choose an output inside outputs/")
    args.output.mkdir(parents=True, exist_ok=True)

    configure()
    models = {"policy": args.policy}
    if args.action == "compare":
        models["original"] = ORIGINAL
    hashes = {name: sha256(path.read_bytes()) for name, path in models.items()}
    rows = []
    report = {
        "source": SOURCE,
        "models": hashes,
        "maze_type": args.maze_type,
        "goal": GOAL.tolist(),
        "arrival_radius_m": 5.0,
        "envelope_radius_m": 0.322,
        "timeout_s": args.timeout,
        "episodes": args.episodes,
        "rows": rows,
    }
    seeds = range(args.seed, args.seed + args.episodes)
    run = partial(episode, args=args, models=models, hashes=hashes)
    pool = (
        nullcontext()
        if args.workers == 1
        else ProcessPoolExecutor(
            max_workers=min(args.workers, args.episodes),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=configure,
        )
    )
    with pool as executor:
        # Iterating in seed order makes the report independent of scheduling.
        for row in (executor.map if executor else map)(run, seeds):
            rows.append(row)
            print(
                f"seed {row['seed']}",
                " ".join(
                    f"{k}: center={row[k]['center']} sphere={row[k]['sphere']} {row[k]['seconds']}s"
                    for k in models
                ),
            )
            report["summary"] = summary(rows, models)
            report["completed"] = len(rows)
            temp = args.output / "report.json.tmp"
            temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temp.replace(args.output / "report.json")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
