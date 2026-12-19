"""Replay final ToF measurements and query the surrounding occupied volume offline."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scale_nav.tof import _VOXEL_M, ToFSensor


def nearest_voxel(sensor, world, radius=0.5):
    """Distance in metres to the closest occupied voxel box, or None beyond radius."""
    x, y, z, _ = world
    origin = np.array([x, z, -y]) / _VOXEL_M - sensor._origin
    shape = np.array(
        [sensor._columns.shape[0], sensor._occupied.shape[1], sensor._columns.shape[1]]
    )
    span = radius / _VOXEL_M
    lo = np.maximum(0, np.floor(origin - span).astype(int) - 1)
    hi = np.minimum(shape, np.ceil(origin + span).astype(int) + 1)
    if (hi <= lo).any():
        return None
    xs, ys, zs = (slice(a, b) for a, b in zip(lo, hi, strict=True))
    col = sensor._columns[xs, zs]
    i, k, j = np.nonzero(sensor._occupied[col, ys])
    if not len(i):
        return None
    offset = np.column_stack((i, j, k)) + lo + 0.5 - origin
    distances = np.linalg.norm(np.maximum(0.0, np.abs(offset) - 0.5), axis=1)
    nearest = float(distances.min() * _VOXEL_M)
    return nearest if nearest <= radius else None


def replay(sensor, row):
    poses = np.array(row["poses"])
    poses[:, 2] += row["floor_y_m"]
    if len(poses) != len(row["commands"]) + 1:
        raise ValueError("Inconsistent flight log")
    ranges, proximity = [], []
    for pose, cmd in list(zip(poses[:-1], row["commands"], strict=True))[-4:]:
        measured = sensor.sense(pose).min(axis=(1, 2))
        np.testing.assert_allclose(measured, cmd["tof_min_m"], atol=1e-6)
        ranges.append(float(measured.min()))
        proximity.append(nearest_voxel(sensor, pose))
    return {
        "scene": row["scene"],
        "episode": row["episode"],
        "policy": row["policy"],
        "last_ranges_m": ranges,
        "last_proximity_m": proximity,
        "impact_proximity_m": nearest_voxel(sensor, poses[-1]),
    }


def audit(nav, variants):
    from scale_nav.render import Camera

    by_scene = defaultdict(list)
    report = {k: [] for k in variants}
    for name in variants:
        root = nav / "runs/dec20" / name / "eval"
        protocol = json.loads((root / "summary.json").read_text())["protocol"]
        if protocol.get("sensor_noise"):
            raise ValueError("Only clean logs can be replayed")
        with (root / "episode_results.jsonl").open() as stream:
            for row in map(json.loads, stream):
                if row["termination"] == "collision":
                    by_scene[row["scene"]].append((name, row))
    for scene, batch in sorted(by_scene.items()):
        sensor = ToFSensor(Camera(nav / "data/interior/scenes" / f"{scene}.gs.ply", device="cpu"))
        for name, row in batch:
            report[name].append(replay(sensor, row))
        print(scene, len(batch), flush=True)
    return report


def verify(result, report):
    for name, rows in result.items():
        model = report["models"][name]
        identities = {(r["scene"], r["episode"], r["policy"]) for r in rows}
        if len(identities) != len(rows) or len(rows) != model["collisions"]:
            raise ValueError("Missing or duplicate contacts")
        for row in rows:
            proximity = row["last_proximity_m"]
            meters = row["last_ranges_m"]
            if not 1 <= len(meters) <= 4 or len(proximity) != len(meters):
                raise ValueError("Wrong contact trajectory length")
            if any(
                v is not None and not 0 <= v <= 0.5 for v in [*proximity, row["impact_proximity_m"]]
            ):
                raise ValueError("Out-of-range voxel")
            if any(not 0 <= v <= 4 for v in meters):
                raise ValueError("Out-of-range sensor")
        measured = sorted((r["last_ranges_m"][-1], min(r["last_ranges_m"])) for r in rows)
        logged = sorted((a, b) for a, b, _ in model["contact_ranges_m"])
        np.testing.assert_allclose(measured, logged, atol=1e-6)
        print(name, len(rows), "contacts verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--groups", nargs="+", default=["copy-static-sig", "copy-static", "sig-static"])
    p.add_argument("--output", type=Path, default=Path("reports/contacts.json"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--report", type=Path, default=Path("reports/updates.json"))
    opts = p.parse_args()
    if opts.verify:
        result = json.loads(opts.output.read_text())
        if set(result) != set(opts.groups):
            raise ValueError("Different contact groups")
        verify(result, json.loads(opts.report.read_text()))
    else:
        result = audit(opts.nav, opts.groups)
        opts.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
