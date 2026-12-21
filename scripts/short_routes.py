"""Select short demonstrations by ID without consulting any benchmark episode."""

import argparse
import hashlib
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from scale_nav.data import habitat_yaw, load_episodes
from scale_nav.short_vln import WINDOW, windows
from scale_nav.tof import _VOXEL_M

LIMITS = {
    "distance_m": 4.5,
    "length_m": 5.0,
    "yaw_travel_deg": 120.0,
    "longest_outside": 4,
}
NEAR_M = 0.75
BEND_M = 0.25


def selected(row):
    return row["initial_in_hfov"] and all(row[k] <= v for k, v in LIMITS.items())


def describe(ep):
    p = ep.body_positions[:, [0, 2]].astype(np.float64)
    line = p[-1] - p[0]
    distance = np.linalg.norm(line)
    length = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
    offset = p - p[0]
    lateral = np.abs(offset[:, 0] * line[1] - offset[:, 1] * line[0]) / max(distance, 1e-6)
    # Actual camera optical centers include the forward offset even for legacy rerenders.
    x, z = (p[-1] - ep.camera_positions[:, [0, 2]]).T
    yaw = habitat_yaw(ep.quats)
    forward = -np.sin(yaw) * x - np.cos(yaw) * z
    right = np.cos(yaw) * x - np.sin(yaw) * z
    angle = np.abs(np.rad2deg(np.arctan2(right, forward)))
    outside = (angle > ep.hfov / 2) & (np.linalg.norm(p - p[-1], axis=1) > NEAR_M)
    longest = max((len(list(seq)) for yes, seq in groupby(outside) if yes), default=0)
    row = {
        "id": ep.episode_id,
        "scene": ep.scene_id,
        "frames": len(p),
        "distance_m": float(distance),
        "length_m": float(length),
        "yaw_travel_deg": float(np.rad2deg(np.abs(ep.actions[:, 2].astype(float)).sum())),
        "initial_offset_deg": float(angle[0]),
        "hfov_deg": float(ep.hfov),
        "initial_in_hfov": bool(angle[0] <= ep.hfov / 2),
        "longest_outside": longest,
        "lateral_m": float(lateral.max()),
    }
    row["keep"] = selected(row)
    return row


def summary(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training key")
    kept = [r for r in rows if r["keep"]]
    ids = [r["id"] for r in kept]
    if not ids:
        raise ValueError("Empty training split")
    return {
        "limits": LIMITS,
        "near_m": NEAR_M,
        "train": len(kept),
        "train_scenes": len({r["scene"] for r in kept}),
        "frames": sum(r["frames"] for r in kept),
        "windows": sum(r["frames"] - WINDOW + 1 for r in kept),
        "lateral_25cm": sum(r["lateral_m"] >= BEND_M for r in kept),
        "ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
    }


def restrict(data, episodes):
    """Rebuild every train-dependent statistic before the optimizer or text fit sees any data."""
    import torch

    if len(episodes) != len(data.rows) or any(
        (ep.episode_id, ep.split) != (row["key"], row["split"])
        for ep, row in zip(episodes, data.rows, strict=True)
    ):
        raise ValueError("Episode key or split mismatch")
    records = [describe(episodes[i]) for i in data.train]
    data.short = summary(records)
    keys = {r["id"] for r in records if r["keep"]}
    data.train = [i for i in data.train if data.rows[i]["key"] in keys]
    data.tr = [data.rows[i] for i in data.train]
    data.train_ids = torch.tensor(data.train, device=data.device)
    data.windows = torch.as_tensor(windows(data.tr), device=data.device)
    if (
        len(data.windows) != data.short["windows"]
        or not torch.isin(data.ids[data.windows], data.train_ids).all()
    ):
        raise ValueError("Filtered window coverage mismatch")
    data.pos_weight = data.windows.numel() / len(data.tr) - 1
    fit = np.concatenate([episodes[i].actions for i in data.train]).astype(np.float64)
    data.mean = torch.tensor(fit.mean(0), device=data.device, dtype=torch.float32)
    data.std = torch.tensor(fit.std(0), device=data.device, dtype=torch.float32)
    if not (data.std > 0).all():
        raise ValueError("Degenerate action scale")
    with np.load(data.root / "pack" / "labels.npz") as packed:
        for key, field in (("action", "actions"), ("prev", "prev")):
            raw = torch.as_tensor(packed[key], device=data.device, dtype=torch.float32)
            setattr(data, field, (raw - data.mean) / data.std)
    print("Selected short routes", data.short, flush=True)


def in_camera(ep):
    """Project the final body position into the actual initial 512 by 288 pinhole camera."""
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_quat(ep.quats[0], scalar_first=True).as_matrix()
    x, y, z = rotation.T @ (ep.body_positions[-1] - ep.camera_positions[0])
    width = -z * np.tan(np.deg2rad(ep.hfov / 2))
    return bool(z < 0 and abs(x) <= width and abs(y) <= width * 288 / 512)


def clear_ray(ep, sensor):
    """Geometric diagnostic only. An unoccluded endpoint does not identify the object."""
    origin = ep.camera_positions[0].astype(float)
    direction = ep.body_positions[-1] - origin
    distance = np.linalg.norm(direction)
    if distance <= 0.23:
        return True
    times = np.arange(0.08, distance - 0.15, 0.02)
    points = origin + times[:, None] * direction / distance
    indices = np.floor(points / _VOXEL_M - sensor._origin).astype(np.int64)
    upper = np.array(
        [sensor._columns.shape[0], sensor._occupied.shape[1], sensor._columns.shape[1]]
    )
    keep = np.all((indices >= 0) & (indices < upper), axis=1)
    x, y, z = indices[keep].T
    return not sensor._occupied[sensor._columns[x, z], y].any()


def audit(source, meshes, scenes=None, workers=2):
    episodes = load_episodes(source, split="train")
    rows = [describe(ep) for ep in episodes]
    for ep, row in zip(episodes, rows, strict=True):
        row["projected"] = in_camera(ep)
    if scenes is not None:
        from concurrent.futures import ThreadPoolExecutor

        from scripts.check_tof_foundation import read_sensor

        def inspect(group):
            name = group[0][0].scene_id
            sensor = read_sensor(scenes / f"{name}.gs.ply")
            for ep, row in group:
                row["clear_ray"] = clear_ray(ep, sensor)

        groups = [
            list(group)
            for _, group in groupby(zip(episodes, rows, strict=True), lambda r: r[0].scene_id)
        ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(inspect, groups)):
                if i % 20 == 0:
                    print("Audited", i + 1, "of", len(groups), flush=True)
    if meshes is not None:
        from scale_nav.navmesh import NavMesh

        known = {}
        for ep, row in zip(episodes, rows, strict=True):
            scene = ep.scene_id
            path = meshes / f"{scene}.navmesh"
            if not path.exists():
                continue
            if scene not in known:
                known[scene] = NavMesh(path)
            mesh = known[scene]
            p = ep.body_positions[:, [0, 2]]
            row["endpoints_legal"] = bool(mesh.contains(p[0]) and mesh.contains(p[-1]))
            row["direct_blocked"] = mesh.first_collision(p[[0, -1]]) is not None
            row["path_legal"] = mesh.first_collision(p) is None
    return {"summary": summary(rows), "episodes": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    p.add_argument("--meshes", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scenes", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    report = audit(args.source, args.meshes, args.scenes, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    print(report["summary"])
