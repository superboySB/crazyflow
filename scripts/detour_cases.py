"""Construct short, obstructed starts for existing HabitatGS-LN targets. Never load policy outputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.spatial.transform import Rotation

from scale_nav.data import load_benchmark, verify_file
from scale_nav.geometry import habitat_poses, wrap
from scale_nav.navmesh import NavMesh

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "assets/detours/cases.json"


def obstruction(mesh, start, end):
    """Blocked chord length, first/last exit and sampled penetration into excluded space."""
    line = sh.LineString([start, end])
    outside = line.difference(mesh.area)
    if outside.is_empty or outside.length < 1e-6:
        return None
    points = sh.points(sh.get_coordinates(outside))
    t = sh.line_locate_point(line, points)
    samples = sh.line_interpolate_point(line, np.arange(0, line.length, 0.02))
    d = float(sh.distance(samples, mesh.area).max())
    return {
        "direct_m": line.length,
        "blocked_m": outside.length,
        "entry_m": float(t.min()),
        "exit_m": float(t.max()),
        "depth_m": d,
    }


def make_start(t, start, yaw):
    """Preserve the benchmark camera rig. Input start is XZ in Habitat metres."""
    pitch = -np.deg2rad(t["cam_pitch_deg"])
    rot = Rotation.from_euler("x", pitch) * Rotation.from_euler("y", yaw - np.pi / 2)
    return {
        "start_xyz": [float(start[0]), t["start_xyz"][1], float(start[1])],
        "start_quat_wxyz": rot.as_quat(scalar_first=True).tolist(),
    }


def bearing(v):
    return np.arctan2(-v[..., 1], v[..., 0])


def propose(mesh, t, target, seed, exclude=None):
    """Draw starts around the original bearing. Retain only routes with a short free detour."""
    start, goal = np.array([t["start_xyz"], t["goal_xyz"]])[:, [0, 2]]
    view = bearing(goal - start)
    original = habitat_poses(t["start_xyz"], t["start_quat_wxyz"])[3]
    side = wrap(original - bearing(target - start))
    rng = np.random.default_rng(seed)
    n = 768 if exclude is None else 4096
    turn = rng.uniform(-0.68, 0.68, n)
    angle = view + turn
    dist = rng.uniform(2.35, 4.45, n)
    origins = goal - np.stack((np.cos(angle), -np.sin(angle)), 1) * dist[:, None]
    yaw = bearing(target - origins) + np.clip(side, -0.36, 0.36)
    pts = sh.points(origins)
    ok = (
        sh.contains(mesh.area, pts)
        & (sh.distance(mesh.area.boundary, pts) > 0.45)
        & (np.linalg.norm(origins - start, axis=1) < 2.65)
        & (np.abs(wrap(yaw - angle)) < 0.45)
    )
    for old in exclude or []:
        ok &= np.linalg.norm(origins - old, axis=1) >= 0.5
    idx = np.flatnonzero(ok)
    if not len(idx):
        return
    lines = sh.linestrings(np.stack([origins[idx], np.broadcast_to(goal, (len(idx), 2))], 1))
    widths = sh.length(sh.difference(lines, mesh.area))
    used = []
    for j in idx[(widths >= 0.55) & (widths < 2.15)]:
        a = origins[j]
        if any(np.linalg.norm(a - old) < 0.65 for old in used):
            continue
        g = obstruction(mesh, a, goal)
        if not g or not (
            0.17 <= g["depth_m"] <= 0.6
            and 0.72 <= g["entry_m"] <= 2.6
            and dist[j] - g["exit_m"] > 0.38
        ):
            continue
        # No maps or targets are available to the flight policy.
        route = mesh.shortest_path(a, goal, max_length=4.95 + 1e-8)
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        if not len(route) or not dist[j] + 0.025 <= length <= 4.95:
            continue
        dev = sh.distance(sh.points(route), sh.LineString([a, goal])).max()
        if not 0.30 <= dev <= 1.05:
            continue
        used.append(a)
        yield {
            **make_start(t, a, yaw[j]),
            "geometry": {
                k: round(float(v), 5)
                for k, v in {**g, "shortest_m": length, "detour_m": dev}.items()
            },
        }
        if len(used) >= 3:
            return


def generate(source, data, resample=False):
    exclude = json.loads(MANIFEST.read_bytes()) if resample else []
    b = load_benchmark(source)
    scenes = {}
    cases = []
    for t in sorted(b["episodes"], key=lambda t: (t["scene_id"], t["episode_id"])):
        s = t["scene_id"]
        if s not in scenes:
            nav = data / "navmeshes" / (s + ".navmesh")
            labels = data / "labels" / (s + ".json")
            verify_file(nav, b["assets"][s]["navmesh"])
            verify_file(labels, b["assets"][s]["labels.json"])
            scenes[s] = (
                NavMesh(nav),
                {str(x["ins_id"]): x for x in json.loads(labels.read_bytes())},
            )
        mesh, labels = scenes[s]
        target = np.array(t["goal_xyz"])[[0, 2]]
        if t["target_mode"] != "doorway":
            obj = labels[str(t["target_instance_id"])]
            target = np.mean([[v["x"], -v["y"]] for v in obj["bounding_box"]], 0)
        eid = t["episode_id"]
        salt = "/refocus-v1" if resample else ""
        seed = int.from_bytes(
            hashlib.sha256((s + "/" + eid + salt).encode()).digest()[:8], "little"
        )
        old = [np.asarray(c["start_xyz"])[[0, 2]] for c in exclude if c["scene"] == s]
        for i, pose in enumerate(propose(mesh, t, target, seed, old if resample else None)):
            tag = "r" if resample else ""
            cases.append({"id": f"{s}-{eid}-{tag}{i}", "scene": s, "episode": eid, **pose})
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("/nav/refs/ScaleNav"))
    p.add_argument("--data", type=Path, default=Path("/nav/data/interior"))
    p.add_argument("--out", type=Path, default=Path("/nav/runs/detours/cases.json"))
    p.add_argument(
        "--resample",
        action="store_true",
        help="Independent starts at least 50 cm from every original detour in the room",
    )
    a = p.parse_args()
    cases = generate(a.source, a.data, a.resample)
    print(len(cases), "generated starts in", len({t["scene"] for t in cases}), "scenes")
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
