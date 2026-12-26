"""Run instrumented, batched Crazyflie flights on procedural worlds or a Gaussian PLY."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import jax
import numpy as np

from crazyflow import physics

from . import flight, infer, model, planner, splat, world


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(trace):
    ticks = trace["ticks"]
    points = np.vstack((trace["state"][0, :3], ticks[:, :3]))
    length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    duration = float(trace["time"][-1])
    distance = np.linalg.norm(points - trace["goal"], axis=-1)
    if not all(
        np.all(np.isfinite(v)) for v in [ticks, trace["ctbr"], trace["costs"], trace["paths"]]
    ):
        raise FloatingPointError("Non-finite rollout")
    return dict(
        result=trace["result"],
        seconds=duration,
        length_m=length,
        speed_mps=length / duration,
        peak_mps=np.linalg.norm(ticks[:, 7:10], axis=-1).max(),
        clearance_m=min(trace["clearance"][0], ticks[:, 17].min()),
        closest_m=distance.min(),
        final_m=distance[-1],
        tracking_m=np.linalg.norm(
            trace["state"][:-1, :3] - trace["reference"][:-1, 0], axis=-1
        ).mean(),
    )


def procedural(name, seeds, args):
    specs = [world.scene(name, s) for s in seeds]
    layouts, start, goal = map(np.stack, zip(*specs))
    # Fixed batch shapes avoid recompilations between scene families. Inactive boxes
    # have zero area and are placed a kilometre away from the working volume.
    boxes = np.zeros((len(seeds), 40, 9), "f")
    boxes[:, :, 0] = 1000
    boxes[:, : layouts.shape[1]] = layouts
    scene = boxes
    if args.camera == "splat":
        clouds = [splat.from_boxes(b, seed=s, count=args.gaussians) for b, s in zip(boxes, seeds)]
        scene = jax.tree.map(lambda *xs: np.stack(xs), *clouds)
    return start, goal, boxes, scene, layouts


def imported(args):
    bounds = np.asarray(args.bounds).reshape(2, 3) if args.bounds else None
    cloud = splat.load_ply(args.ply, bounds=bounds, max_points=args.gaussians)
    if args.boxes:
        boxes = np.load(args.boxes, allow_pickle=False).astype("f")
    else:
        boxes = splat.proxy_boxes(cloud, min_alpha=args.alpha, sigma=args.sigma)
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 9
        or not len(boxes)
        or not np.isfinite(boxes).all()
        or not (boxes[:, 3:6] > 0).all()
    ):
        raise ValueError("Collision geometry must contain positive finite [N,9] boxes")
    print(len(cloud.alpha), "Gaussians,", len(boxes), "collision boxes")
    scene = jax.tree.map(lambda x: x[None], cloud)
    return (
        np.array([args.start], "f"),
        np.array([args.goal], "f"),
        boxes[None],
        scene,
        boxes[None],
    )


def run(args):
    expected = {"depth", "plan"} if args.mode == "depth" else {"rgb", "plan"}
    params = model.load(args.model, expected)
    make = flight.make_step(args.speed, args.camera, args.mode)
    args.out.mkdir(parents=True, exist_ok=False)
    folder = args.out / "flights"
    folder.mkdir()
    manifest = dict(
        **vars(args),
        jax=jax.__version__,
        device=jax.devices()[0].device_kind,
        precision=jax.config.jax_default_matmul_precision,
        xla_flags=os.environ.get("XLA_FLAGS", ""),
        sha256={
            str(p): digest(p) for p in (args.model, physics.PARAM_FILE, args.ply, args.boxes) if p
        },
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    rows = []
    for name in args.scene:
        for begin in range(0, args.episodes, args.batch):
            seeds = list(
                range(args.seed + begin, args.seed + min(begin + args.batch, args.episodes))
            )
            start, goal, boxes, scene, layouts = (
                imported(args) if args.ply else procedural(name, seeds, args)
            )
            traces = flight.rollout(
                make, params, start, goal, boxes, scene, args.seconds, args.tolerance
            )
            for i, trace in enumerate(traces):
                meta = dict(
                    scene=name, seed=seeds[i], mode=args.mode, camera=args.camera, speed=args.speed
                )
                row = dict(**meta, **metrics(trace))
                rows.append(row)
                if args.save_all or seeds[i] - args.seed in args.save:
                    np.savez_compressed(
                        folder / f"{name}-{seeds[i]}.npz", boxes=layouts[i], **meta, **trace
                    )
        group = [r for r in rows if r["scene"] == name]
        print(
            name,
            {k: sum(r["result"] == k for r in group) for k in ("success", "collision", "timeout")},
        )
    with (args.out / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("arrivals", sum(r["result"] == "success" for r in rows), "/", len(rows))
    return rows


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=infer.DEFAULT)
    p.add_argument("--mode", choices=["rgb", "depth", "single"], default="rgb")
    p.add_argument("--camera", choices=["ray", "shade", "matte", "splat"], default="ray")
    p.add_argument("--scene", nargs="+", choices=world.SCENES)
    p.add_argument("--seed", type=int, default=7300)
    p.add_argument("--episodes", type=int, default=1, help="per scene")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--speed", type=float, default=planner.SPEED)
    p.add_argument("--seconds", type=float, default=15)
    p.add_argument("--tolerance", type=float, default=0.90, help="arrival radius, metres")
    p.add_argument("--save", nargs="*", type=int, default=[0], help="zero-based indices per scene")
    p.add_argument("--save-all", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    group = p.add_argument_group("Gaussian scenes")
    group.add_argument("--gaussians", type=int, help="budget for synthetic (8192) or PLY (32768)")
    group.add_argument("--ply", type=Path)
    group.add_argument("--bounds", nargs=6, type=float)
    group.add_argument("--start", nargs=3, type=float)
    group.add_argument("--goal", nargs=3, type=float)
    group.add_argument("--boxes", type=Path, help="optional registered solid geometry N x 9 NPY")
    group.add_argument("--alpha", type=float, default=0.5)
    group.add_argument("--sigma", type=float, default=1.5)
    args = p.parse_args(argv)
    if args.ply:
        if args.scene or args.episodes != 1 or args.start is None or args.goal is None:
            p.error("PLY requires --start and --goal, a single episode and no --scene")
        args.scene = ["ply"]
        args.camera = "splat"
    elif any(v is not None for v in (args.bounds, args.boxes, args.start, args.goal)):
        p.error("--bounds, --boxes, --start and --goal require a PLY")
    args.scene = args.scene or world.SCENES
    if args.gaussians is None:
        args.gaussians = 32768 if args.ply else 8192
    if (
        min(args.episodes, args.batch, args.gaussians) <= 0
        or args.seed < 0
        or not 0 < args.speed <= 10
        or not 0 < args.tolerance
        or not args.seconds >= 0.1
        or not np.isclose(args.seconds * 10, round(args.seconds * 10))
    ):
        p.error(
            "Expected positive counts and tolerance, positive multiples of 0.1 s and 0 < speed <= 10"
        )
    return args


if __name__ == "__main__":
    run(arguments())
