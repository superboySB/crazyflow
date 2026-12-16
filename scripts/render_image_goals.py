"""Build fixed, synthetic endpoint images for the 157 HabitatGS-LN tasks.

The release specifies goal positions but no terminal view. The horizontal
heading is the start-to-goal chord, fixed before rendering. Never select a
view using a trajectory, target visibility, semantic score, or policy output.
"""

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from shapely import LineString, MultiPoint, Point

from scale_nav.data import load_benchmark, verify_file
from scale_nav.geometry import benchmark_camera, wrap
from scale_nav.navmesh import NavMesh
from scripts.evaluate_full import key, save, split
from scripts.replay_full import sha256

SHAPE = (288, 512, 3)
PROTOCOL = "habitatgs_ln_start_to_goal_chord_v1"


def goal_camera(task):
    """Convert Habitat floor XYZ to Crazyflow XY-height and apply the official sensor."""
    start = np.asarray(task["start_xyz"], dtype=float)
    goal = np.asarray(task["goal_xyz"], dtype=float)
    dx, dz = (goal - start)[::2]
    if not np.isfinite([dx, dz]).all() or np.hypot(dx, dz) < 1e-8:
        raise ValueError("Expected distinct start and goal points")
    yaw = np.arctan2(-dz, dx)
    pose = [goal[0], -goal[2], goal[1] + task["cam_height_m"], yaw]
    return benchmark_camera(pose, task["cam_pitch_deg"], task["cam_forward_m"])


def box_in_frustum(vertices, center, rotation, hfov):
    """Geometric overlap only, without claiming unoccluded object visibility.

    A 3D box intersects the frustum iff a convex combination of its corners
    satisfies all five half-spaces. The OpenGL camera looks along local -Z.
    """
    x, y, z = ((vertices - center) @ rotation).T
    w = np.tan(np.deg2rad(hfov) / 2)
    h = w * SHAPE[0] / SHAPE[1]
    inequalities = np.stack([x + w * z, -x + w * z, y + h * z, -y + h * z, z])
    result = linprog(
        np.zeros(len(x)),
        A_ub=inequalities,
        b_ub=[0, 0, 0, 0, -0.01],
        A_eq=np.ones((1, len(x))),
        b_eq=[1],
        method="highs",
    )
    if result.status not in (0, 2):
        raise RuntimeError(result.message)
    return result.success


def geometry_audit(task, mesh, labels, center, rotation):
    start = np.asarray(task["start_xyz"], dtype=float)[::2]
    goal = np.asarray(task["goal_xyz"], dtype=float)
    end = goal[::2]
    distance = mesh.distance(start, end)
    if not np.isfinite(distance) or distance <= 0 or abs(mesh.floor_y - goal[1]) > 1e-5:
        raise ValueError(f"Unreachable or off-floor goal {key(task)}")
    ray = -rotation[:, 2]
    direction = (end - start) / np.linalg.norm(end - start)
    deviation = wrap(np.arctan2(ray[2], ray[0]) - np.arctan2(direction[1], direction[0]))
    info = {
        "scene": task["scene_id"],
        "episode": task["episode_id"],
        "path_m": distance,
        "straight_walkable": mesh.first_collision([start, end]) is None,
        "floor_error_m": abs(mesh.floor_y - goal[1]),
        "snap_m": float(np.linalg.norm(mesh.snap(end) - end)),
        "camera_over_walkable_area": mesh.contains(center[::2]),
        "heading_error_deg": abs(np.degrees(deviation)),
        "target_mode": task["target_mode"],
    }
    if task["target_mode"] != "doorway":
        item = labels[str(task["target_instance_id"])]
        # InteriorGS Z-up box corners -> Habitat Y-up world coordinates.
        vertices = np.array([[p["x"], p["z"], -p["y"]] for p in item["bounding_box"]])
        footprint = MultiPoint(vertices[:, ::2]).convex_hull
        spine = LineString([end - 0.18 * direction, end + 0.18 * direction])
        info.update(
            label_matches=item["label"] == task["target_label"],
            center_to_footprint_m=footprint.distance(Point(end)),
            body_to_footprint_m=max(0.0, footprint.distance(spine) - 0.25),
            box_intersects_frustum=box_in_frustum(vertices, center, rotation, task["hfov_deg"]),
        )
    return info


def write_image(folder, task, rgb):
    scene, episode = key(task)
    path = folder / "images" / f"{scene}__{episode}.npy"
    if rgb.shape != SHAPE or rgb.dtype != np.uint8 or not rgb.any():
        raise ValueError(f"Invalid RGB for {key(task)}")
    partial = path.with_suffix(".partial.npy")
    np.save(partial, rgb, allow_pickle=False)
    partial.replace(path)
    return {
        "scene": scene,
        "episode": episode,
        "file": str(path.relative_to(folder)),
        "sha256": sha256(path),
    }


def render(args, benchmark, tasks):
    from scale_nav.render import Camera

    (args.output / "images").mkdir(parents=True, exist_ok=True)
    rows, audit = [], []
    for scene, batch in groupby(tasks, key=lambda t: t["scene_id"]):
        ply = args.data / "scenes" / f"{scene}.gs.ply"
        path = args.data / "navmeshes" / f"{scene}.navmesh"
        objects = args.data / "labels" / f"{scene}.json"
        for file, name in ((ply, "gs.ply"), (path, "navmesh"), (objects, "labels.json")):
            verify_file(file, benchmark["assets"][scene][name])
        mesh = NavMesh(path)
        labels = {str(it["ins_id"]): it for it in json.loads(objects.read_text())}
        camera = Camera(ply)
        for task in batch:
            center, rotation = goal_camera(task)
            record = geometry_audit(task, mesh, labels, center, rotation)
            rgb = camera.rgb(center, rotation, task["hfov_deg"])
            rows.append(write_image(args.output, task, rgb))
            audit.append(
                {
                    **record,
                    "rgb_std": float(rgb.std()),
                    "scene_sha256": benchmark["assets"][scene]["gs.ply"]["sha256"],
                }
            )
        del camera
        print(f"{scene} {len(rows)}/{len(tasks)} images", flush=True)
    save(
        args.output / f"shard-{args.shard}.json",
        {"protocol": PROTOCOL, "rows": rows, "audit": audit},
    )


def publish(output, tasks, shards):
    entries = {}
    for shard in range(shards):
        part = json.loads((output / f"shard-{shard}.json").read_text())
        if part["protocol"] != PROTOCOL:
            raise ValueError(f"Incompatible shard {shard}")
        for task, row, info in zip(
            split(tasks, shard, shards), part["rows"], part["audit"], strict=True
        ):
            scene, eid = key(task)
            expected = f"images/{scene}__{eid}.npy"
            if (
                (row["scene"], row["episode"]) != (scene, eid)
                or (info["scene"], info["episode"]) != (scene, eid)
                or row["file"] != expected
                or (scene, eid) in entries
            ):
                raise ValueError(f"Unexpected record for {scene}/{eid}")
            path = output / expected
            verify_file(path, row)
            rgb = np.load(path, allow_pickle=False)
            if rgb.shape != SHAPE or rgb.dtype != np.uint8 or not rgb.any():
                raise ValueError(f"Bad image at {path}")
            entries[(scene, eid)] = (row, info)
    rows, info = zip(*(entries[key(task)] for task in tasks), strict=True)
    save(output / "audit.json", {"protocol": PROTOCOL, "rows": info})
    save(
        output / "manifest.json",
        {"protocol": PROTOCOL, "shape": SHAPE, "dtype": "uint8", "color": "RGB", "rows": rows},
    )
    print(f"Verified {len(rows)} fixed goal images", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "data", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= 45:
        parser.error("Expected 0 <= shard < shards <= 45")
    benchmark = load_benchmark(args.source)
    tasks = sorted(benchmark["episodes"], key=key)
    if (
        len(tasks) != 157
        or len({key(t) for t in tasks}) != 157
        or len({t["scene_id"] for t in tasks}) != 45
    ):
        raise ValueError("Expected 157 unique tasks from 45 benchmark scenes")
    if not args.merge:
        if (args.output / "manifest.json").exists():
            raise FileExistsError("A published pack already exists at this destination")
        render(args, benchmark, split(tasks, args.shard, args.shards))
    if args.merge or args.shards == 1:
        publish(args.output, tasks, args.shards)


if __name__ == "__main__":
    main()
