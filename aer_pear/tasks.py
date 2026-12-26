"""Build fixed-start, goal-conditioned VLN tasks from mesh and object labels only.

Synthetic splits use the public scene list, not trajectories, rendered frames,
or policy decisions. Test is an untouched HabitatGS-LN panel with diagnostics.
All geometry here is Habitat [x,z]. Positive bearings turn to image right.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.spatial.transform import Rotation
from shapely.ops import nearest_points

from aer_pear.assets import PUBLIC, verify_labels
from scale_nav.data import habitat_yaw, load_benchmark, prepare_task, verify_file
from scale_nav.navmesh import NavMesh

# Fixed before training. Include the original public validation room in validation.
VAL = {"0047_839892", "0113_839991", "0191_840178", "0039_839888"}
NOVEL = {"0034_839886", "0121_840013", "0206_840163", "0405_840145"}
HEIGHT, OFFSET, HFOV = 0.352846, 0.35, 88.0
THRESHOLD, SPINE = 1.25 + 0.25, 0.18
REACH = THRESHOLD + SPINE
# Keep the actual source label in each row. Wording is for the instruction only.
FURNITURE = set(
    """chair|stool|table|sofa|armchair|plant|floor lamp|cabinet|shelf|wardrobe|
desk|refrigerator|freezer|monitor|computer|printer|bed|water dispenser|shopping cart|trash can|
display stand|storage rack|side table|display cabinet|storage cabinet|bedside table|high chair|
washing machine|massage chair|conference table|sculpture|flowerpot|air purifier|musical instrument|
microwave oven|barrel|tent|toy|ball|vase|fireplace|piano|climbing frame|box|basket|partition|
ornament|table lamp|speaker|counter""".replace("\n", "").split("|")
)
ALIASES = {
    "teatable": "coffee table",
    "multi person sofa": "sofa",
    "tv": "television",
    "reception": "reception desk",
    "goods shelves": "shelving unit",
    "landscape plants": "plant",
    "amusement facilities": "play equipment",
    "sports equipment": "exercise equipment",
    "medical devices": "medical equipment",
    "decorative painting": "painting",
    "flat exhibition stand": "display stand",
    "table and chair combination": "table with chairs",
}


@dataclass
class Object:
    uid: str
    label: str
    name: str
    polygon: sh.Polygon
    center: np.ndarray
    low: float
    high: float


def split_rooms(scenes: dict) -> dict:
    if (
        len(scenes) != 38
        or VAL & NOVEL
        or not (VAL | NOVEL) <= scenes.keys()
        or {s for s, info in scenes.items() if info["split"] != "train"} != {"0047_839892"}
    ):
        raise ValueError("Unexpected public room manifest")
    return {s: "val" if s in VAL else "novel" if s in NOVEL else "train" for s in sorted(scenes)}


def objects(labels: Path, floor: float):
    raw = json.loads(labels.read_bytes())
    counts = Counter(str(o.get("ins_id")) for o in raw)
    candidates, blocks = [], []
    for item in raw:
        if not item.get("bounding_box"):
            continue
        box = np.array([[pt["x"], -pt["y"], pt["z"]] for pt in item["bounding_box"]])
        low, high = float(box[:, 2].min()), float(box[:, 2].max())
        dx, dz = np.ptp(box[:, :2], axis=0)
        if low > floor + 1.65 or high < floor + 0.04 or min(dx, dz) < 0.01:
            continue
        poly = sh.MultiPoint(box[:, :2]).convex_hull
        if poly.area < 0.002:
            continue
        label = item["label"]
        key = label.lower().replace("_", " ").strip()
        name = ALIASES.get(key, key if key in FURNITURE else "")
        uid = str(item["ins_id"])
        obj = Object(uid, label, name, poly, np.asarray(poly.centroid.coords[0]), low, high)
        if key not in ("floor", "ceiling", "carpet", "room") and high - low > 0.14:
            blocks.append(obj)
        if (
            name
            and counts[uid] == 1
            and 0.245 <= max(dx, dz) <= 4.3
            and poly.area >= 0.032
            and high - low >= 0.23
            and low < floor + 1.12
            and high > floor + 0.14
        ):
            candidates.append(obj)
    return sorted(candidates, key=lambda o: o.uid), blocks


def unit(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def bearing(vector):
    return np.arctan2(vector[..., 1], vector[..., 0])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def free_segment(mesh, start, end):
    """Truncate one ray at its first exit, including any thin internal gap."""
    line = sh.LineString([start, end])
    if mesh.area.covers(line):
        return line
    outside = line.difference(mesh.area)
    length = np.min(sh.line_locate_point(line, sh.points(sh.get_coordinates(outside))))
    return sh.LineString([start, line.interpolate(length).coords[0]])


def diagnostics(mesh, start, goal, yaw, polygon):
    """Straight uses initial yaw. Strict excludes early stops on the ray to the marker."""
    chord = free_segment(mesh, start, goal)
    blocked = chord.length + 1e-6 < np.linalg.norm(goal - start)
    forward = unit(yaw)
    ray = free_segment(mesh, start, start + forward * 100.0)
    if polygon is None:
        # Sample 100 locations on the ray for the three official doorway tasks.
        # Their scoring uses geodesic distance, without a semantic footprint.
        straight = any(
            mesh.distance(p, goal) < 1.25 for p in np.linspace(start, ray.coords[-1], 100)
        )
        anchor = goal
        strict = False
    else:
        spine = sh.LineString(
            [start - SPINE * forward, np.asarray(ray.coords[-1]) + SPINE * forward]
        )
        straight = spine.distance(polygon) <= THRESHOLD
        anchor = np.array(polygon.centroid.coords[0])
        strict = blocked and chord.distance(polygon) > REACH + 0.001
    return {
        "blocked": bool(blocked),
        "straight": bool(straight),
        "strict": bool(strict),
        "bearing_deg": round(float(np.degrees(wrap(bearing(anchor - start) - yaw))), 3),
    }


def visible(target, camera, yaw, height, blocks, tree):
    """Project a point in the box, rejecting intersection with another annotated box.

    Box geometry gives a visibility proxy. Unlabelled occluders and the visual
    quality of a 3DGS reconstruction cannot be inferred here.
    """
    delta = target.center - camera
    depth = float(delta @ unit(yaw))
    slope = np.tan(np.radians(HFOV / 2 - 2))
    if depth <= 0 or abs(delta @ unit(yaw + np.pi / 2)) >= depth * slope:
        return False
    # The higher sample can see furniture over a low obstacle.
    top = min(target.high - 0.08, height + 0.46 * depth)
    bottom = max(target.low + 0.08, height - 0.46 * depth)
    if top <= bottom:
        return False
    # A minimum projected box at the benchmark resolution rejects thin slivers.
    focal = 256 / np.tan(np.radians(HFOV / 2))
    vertices = np.asarray(target.polygon.exterior.coords) - camera
    widths = vertices @ unit(yaw + np.pi / 2)
    horizontal = focal * widths / np.maximum(vertices @ unit(yaw), 1e-4)
    if np.ptp(horizontal.clip(-256, 256)) < 12 or (top - bottom) * focal / depth < 9:
        return False
    line = sh.LineString([camera, target.center])
    distance = line.length
    if distance <= 0:
        return False
    endpoint = sh.line_locate_point(
        line, nearest_points(sh.Point(camera), line.intersection(target.polygon))[1]
    )
    ray = sh.LineString([camera, line.interpolate(max(endpoint - 0.01, 0.0)).coords[0]])
    choices = np.array([top, (bottom + top) / 2, bottom])
    clear = np.ones(3, dtype=bool)
    for k in tree.query(ray, predicate="intersects"):
        other = blocks[k]
        if (
            other.uid == target.uid
            or other.high < min(height, bottom)
            or other.low > max(height, top)
        ):
            continue
        t = (
            sh.line_locate_point(
                line, sh.points(sh.get_coordinates(ray.intersection(other.polygon)))
            )
            / distance
        )
        if not t.size:
            continue
        heights = height + (choices[:, None] - height) * np.array([t.min(), t.max()])
        clear &= (heights.min(1) > other.high) | (heights.max(1) < other.low)
        if not clear.any():
            return False
    return True


class Room:
    """Per-scene spatial index, candidate aims and language disambiguation."""

    def __init__(self, mesh, labels):
        self.mesh = mesh
        self.targets, self.blocks = objects(labels, mesh.floor_y)
        self.tree = sh.STRtree([o.polygon for o in self.blocks])
        self.centers = np.stack([o.center for o in self.targets])
        self.inset = mesh.area.buffer(-0.12)

    def try_target(self, start, yaw, target, easy):
        camera = start + OFFSET * unit(yaw)
        if not self.mesh.area.covers(sh.LineString([start, camera])):
            return None
        poly = target.polygon
        distance = poly.distance(sh.Point(start))
        if distance < 2.4 or distance > 6.65:
            return None
        if not visible(target, camera, yaw, self.mesh.floor_y + HEIGHT, self.blocks, self.tree):
            return None
        near = nearest_points(sh.Point(start), poly)[1]
        # The marker is in free space, not the object's inaccessible centroid.
        point = sh.Point(start + (np.asarray(near.coords[0]) - start) * (1 - 0.68 / distance))
        goal = np.array(nearest_points(point, self.inset)[1].coords[0])
        if sh.Point(goal).distance(poly) > 1.13 or np.linalg.norm(goal - start) > 6.0:
            return None
        ds = diagnostics(self.mesh, start, goal, yaw, poly)
        if ds["straight"] != easy:
            return None
        path = self.mesh.shortest_path(start, goal, max_length=6.0)
        if not len(path):
            return None
        route = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if not 2.0 <= route <= 6.0:
            return None
        quat = Rotation.from_euler("y", -yaw - np.pi / 2).as_quat(scalar_first=True)
        return dict(
            start_xyz=[float(start[0]), self.mesh.floor_y, float(start[1])],
            goal_xyz=[float(goal[0]), self.mesh.floor_y, float(goal[1])],
            start_quat_wxyz=quat.tolist(),
            cam_height_m=HEIGHT,
            cam_pitch_deg=0.0,
            cam_forward_m=OFFSET,
            hfov_deg=HFOV,
            target_mode="object",
            target_label=target.label,
            target_instance_id=target.uid,
            action_convention="scan2d_body_forward_right_clockwise",
            geodesic_m=route,
            **ds,
        )

    def proposals(self, start, rng, mode, counts):
        d = self.centers - start
        distance = np.linalg.norm(d, axis=1)
        indexes = np.flatnonzero((distance >= 2.45) & (distance <= 7.65))
        yaw = bearing(d)
        rng.shuffle(indexes)
        group = sorted(indexes, key=lambda j: counts[self.targets[j].uid])[:18]
        if mode == "pair":
            for i, j in combinations(group, 2):
                angle = wrap(yaw[j] - yaw[i])
                a, b = self.targets[i], self.targets[j]
                if not 0.72 < abs(angle) < 1.24 or a.name == b.name:
                    continue
                # Disjoint success sets even if the agent could stop at one position
                # and turn to face each candidate independently.
                if a.polygon.distance(b.polygon) < 2 * REACH + 0.025:
                    continue
                yield (i, j), yaw[i] + angle / 2
        else:
            for i in group:
                turn = (
                    rng.uniform(-0.12, 0.12)
                    if mode == "easy"
                    else rng.choice([-1.0, 1.0]) * rng.uniform(0.36, 0.605)
                )
                yield (i,), yaw[i] + turn

    def phrase(self, target, start, yaw):
        # An off-axis class with more than one instance in the cone needs a side cue.
        angle = wrap(bearing(target.center - start) - yaw)
        others = [o for o in self.targets if o.name == target.name and o.uid != target.uid]
        ambiguous = False
        for other in others:
            offset = other.center - start
            if np.linalg.norm(offset) > 7.8:
                continue
            phi = wrap(bearing(offset) - yaw)
            if abs(phi) > 0.78:
                continue
            if not visible(
                other,
                start + OFFSET * unit(yaw),
                yaw,
                self.mesh.floor_y + HEIGHT,
                self.blocks,
                self.tree,
            ):
                continue
            if abs(angle) < 0.16 or angle * phi >= 0 or abs(phi) < 0.12:
                return None
            ambiguous = True
        side = (" on your right" if angle > 0 else " on your left") if ambiguous else ""
        return target.name + side


def generate_room(info):
    """Use a separate random stream for each room, independent of worker scheduling."""
    nav, scene, spec, split, n = info
    meshfile = nav / "data/navmeshes" / f"{scene}.navmesh"
    verify_file(meshfile, spec["navmesh"])
    mesh = NavMesh(meshfile)
    room = Room(mesh, nav / "refs/labels" / f"{scene}.json")
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(("pear-v1/" + scene).encode()).digest()[:8], "little")
    )
    starts = mesh.area.buffer(-0.3)
    box = np.array(starts.bounds).reshape(2, 2)
    points = rng.uniform(*box, size=(18000, 2))
    points = points[sh.contains(starts, sh.points(points))]
    used = []
    tasks = []
    counts = Counter()
    # Prefer pairs. Reserve up to one fifth for easy approaches. The remaining
    # quota goes to turns. Never relax the geometric checks to fill a quota.
    for mode in ("pair", "easy", "turn"):
        quota = {"pair": n // 4, "easy": n // 5, "turn": n - len(tasks)}[mode]
        for start in points[:1250]:
            if not quota:
                break
            if used and np.min(np.sum((np.asarray(used) - start) ** 2, axis=1)) < 0.28**2:
                continue
            for targets, yaw in room.proposals(start, rng, mode, counts):
                batch = []
                for j in targets:
                    target = room.targets[j]
                    row = room.try_target(start, yaw, target, mode == "easy")
                    if row is None:
                        break
                    command = room.phrase(target, start, yaw)
                    if command is None:
                        break
                    batch.append((row, command))
                if len(batch) != len(targets):
                    continue
                pair = f"{scene}-p{len(used):03d}" if mode == "pair" else None
                used.append(start)
                verb = rng.choice(["Fly to", "Go to", "Move closer to", "Approach"])
                for row, phrase in batch:
                    row.update(
                        instruction=f"{verb} the {phrase} and stop nearby.",
                        side_cue=" on your " in phrase,
                    )
                    eid = f"pear-{len(tasks):04d}"
                    tasks.append(
                        dict(
                            row,
                            scene_id=scene,
                            episode_id=eid,
                            id=f"{scene}-{eid}",
                            pair=pair,
                            split=split,
                        )
                    )
                    counts[row["target_instance_id"]] += 1
                quota -= 1
                break
    print(
        scene,
        split,
        len(room.targets),
        "targets",
        len(tasks),
        "tasks",
        sum(bool(r["pair"]) for r in tasks) // 2,
        "pairs",
        sum(r["straight"] for r in tasks),
        "easy",
        sum(r["strict"] for r in tasks),
        "strict",
        flush=True,
    )
    return tasks


def benchmark(nav):
    """Keep every official test field. Only add IDs and geometric diagnostics."""
    b = load_benchmark(nav / "refs/ScaleNav")
    meshes = {}
    rows = []
    for t in b["episodes"]:
        scene = t["scene_id"]
        label = nav / "data/interior/labels" / f"{scene}.json"
        if scene not in meshes:
            meshfile = nav / "data/interior/navmeshes" / f"{scene}.navmesh"
            verify_file(meshfile, b["assets"][scene]["navmesh"])
            verify_file(label, b["assets"][scene]["labels.json"])
            meshes[scene] = NavMesh(meshfile)
        mesh = meshes[scene]
        start, goal = np.array([t["start_xyz"], t["goal_xyz"]])[:, [0, 2]]
        yaw = -np.pi / 2 - habitat_yaw(t["start_quat_wxyz"])
        prepared = prepare_task(t, label)
        foot = prepared["target_contract"].get("semantic_target_footprint_world_xz")
        ds = diagnostics(mesh, start, goal, yaw, sh.Polygon(foot) if foot else None)
        rows.append(
            dict(
                t,
                id=f"{scene}-{t['episode_id']}",
                split="test",
                side_cue=any(side in t["instruction"].lower() for side in ("left", "right")),
                pair=None,
                geodesic_m=mesh.distance(start, goal),
                **ds,
            )
        )
    if len(rows) != 157 or len(meshes) != 45:
        raise ValueError("Incomplete official test panel")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav", type=Path, default=Path("/nav"))
    parser.add_argument("--out", type=Path, default=Path("/nav/runs/tasks.json"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--per-room",
        type=int,
        default=128,
        help="Maximum generated tasks per public room, before geometry exclusions",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.per_room < 1:
        parser.error("Choose positive worker and task counts")
    verify_labels(args.nav / "refs/labels")
    scenes = json.loads(PUBLIC.read_bytes())["scenes"]
    splits = split_rooms(scenes)
    test = benchmark(args.nav)
    if scenes.keys() & {r["scene_id"] for r in test}:
        raise ValueError("Training and test panels overlap")
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.nav, s, scenes[s], splits[s], args.per_room) for s in splits]
        rows = [r for block in pool.map(generate_room, jobs) for r in block] + test
    if splits.keys() - {r["scene_id"] for r in rows}:
        raise ValueError("At least one public scene has no generated tasks")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    for split in ("train", "val", "novel", "test"):
        panel = [r for r in rows if r["split"] == split]
        pairs = {r["pair"] for r in panel if r["pair"]}
        hinted = {r["pair"] for r in panel if r["side_cue"]}
        print(
            split,
            len(panel),
            "tasks,",
            len({r["scene_id"] for r in panel}),
            "rooms,",
            len({r["target_label"] for r in panel}),
            "labels,",
            len(pairs),
            "pairs,",
            len(pairs - hinted),
            "pairs without side cues,",
            sum(r["straight"] for r in panel),
            "straight,",
            sum(r["blocked"] for r in panel),
            "blocked,",
            sum(r["strict"] for r in panel),
            "strict",
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(rows, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
    pending = args.out.with_suffix(".partial")
    pending.write_text(payload)
    pending.replace(args.out)
    print("SHA-256", hashlib.sha256(payload.encode()).hexdigest())


if __name__ == "__main__":
    main()
