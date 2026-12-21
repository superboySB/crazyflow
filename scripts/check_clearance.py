"""Compare every range zone to a separate GEOS intersection and replay pre-impact rays."""

import argparse
import json
from pathlib import Path

import numpy as np
import shapely as sh

from scale_nav.clearance import ClearanceSensor
from scale_nav.data import load_benchmark
from scale_nav.geometry import habitat_poses
from scale_nav.navmesh import NavMesh
from scale_nav.tof import BODY_RAYS, MAX_RANGE_M


def reference(mesh, world):
    """Rotate all rays independently and intersect their finite projections in GEOS."""
    x, y, _, yaw = world
    origin = np.array([x, -y])
    rays = BODY_RAYS.reshape(-1, 3).astype(float)
    angles = np.arctan2(rays[:, 1], rays[:, 0]) + yaw
    scale = np.linalg.norm(rays[:, :2], axis=-1)
    tips = origin + MAX_RANGE_M * scale[:, None] * np.stack((np.cos(angles), -np.sin(angles)), 1)
    lines = sh.linestrings(np.stack((np.broadcast_to(origin, tips.shape), tips), 1))
    hits = sh.intersection(lines, mesh.area.boundary)
    return np.nan_to_num(sh.distance(hits, sh.Point(origin)) / scale, nan=MAX_RANGE_M)


def audit(nav, trials):
    scenes = {}
    for task in load_benchmark(nav / "refs/ScaleNav")["episodes"]:
        scene = task["scene_id"]
        mesh = scenes.setdefault(scene, None)
        if mesh is None:
            mesh = NavMesh(nav / "data/interior/navmeshes" / (scene + ".navmesh"))
            scenes[scene] = (mesh, ClearanceSensor(mesh), [])
        world = habitat_poses(task["start_xyz"], task["start_quat_wxyz"])
        scenes[scene][2].append(world)

    collisions = []
    for name, path in trials.items():
        with path.open() as f:
            for r in map(json.loads, f):
                if r["termination"] != "collision":
                    continue
                mesh, sensor, sample = scenes[r["scene"]]
                poses = np.array(r["poses"][:-1])[-4:]
                poses[:, 2] += r["floor_y_m"]
                sample.extend(poses)
                raw = [min(c["tof_min_m"]) for c in r["commands"][-4:]]
                dist = [float(sensor.sense(p).min()) for p in poses]
                collisions.append(
                    {
                        "trial": name,
                        "scene": r["scene"],
                        "episode": r["episode"],
                        "policy": r["policy"],
                        "original": raw,
                        "clearance": dist,
                    }
                )
    errors = []
    for mesh, sensor, poses in scenes.values():
        for pose in poses:
            pred = sensor.sense(pose)
            errors.extend(np.abs(pred.ravel() - reference(mesh, pose)))
    if len(scenes) != 45 or not np.isfinite(errors).all() or max(errors) > 1e-5:
        raise ValueError("Invalid geometry audit")
    return {
        "scenes": len(scenes),
        "poses": len(errors) // 256,
        "rays": len(errors),
        "max_error_m": float(max(errors)),
        "collisions": collisions,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--original", type=Path, default=Path("/nav/runs/room"))
    p.add_argument("--output", type=Path, default=Path("/nav/runs/clearance.json"))
    opt = p.parse_args()
    data = audit(
        opt.nav,
        {
            n: opt.original / n.replace("copy-static-sig", "splat") / "eval/episode_results.jsonl"
            for n in ("copy-static-sig", "copy-static-sig-bc")
        },
    )
    print(data["rays"], data["max_error_m"])
    opt.output.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
