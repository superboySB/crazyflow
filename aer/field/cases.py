"""Freeze new short, blocked starts before running any policy, and audit scene membership."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely as sh
from scale_nav.data import load_benchmark, load_episodes, verify_file
from scale_nav.geometry import habitat_poses, wrap
from scale_nav.navmesh import NavMesh
from scripts.detour_cases import MANIFEST, bearing, make_start, obstruction
from scripts.short_routes import describe, summary


def sample(mesh: NavMesh, task: dict, target: np.ndarray, avoid: list[np.ndarray]) -> dict | None:
    """At most one new viewpoint per non-door episode, independent of policy outcomes."""
    start, goal = np.array([task["start_xyz"], task["goal_xyz"]])[:, [0, 2]]
    key = f"field-v2/{task['scene_id']}/{task['episode_id']}"
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
    n = 4096
    azimuth = bearing(goal - start) + rng.uniform(-0.91, 0.91, n)
    radius = rng.uniform(2.7, 5.2, n)
    origins = goal - np.stack([np.cos(azimuth), -np.sin(azimuth)], 1) * radius[:, None]
    look = habitat_poses(task["start_xyz"], task["start_quat_wxyz"])[3]
    yaw = bearing(target - origins) + np.clip(wrap(look - bearing(target - start)), -0.40, 0.40)
    pts = sh.points(origins)
    keep = (
        sh.contains(mesh.area, pts)
        & (sh.distance(mesh.area.boundary, pts) > 0.42)
        & (np.linalg.norm(origins - start, axis=1) < 3.1)
        & (np.abs(wrap(yaw - azimuth)) < 0.55)
    )
    for p in avoid:
        keep &= np.linalg.norm(origins - p, axis=1) >= 0.40
    idx = np.flatnonzero(keep)
    if not idx.size:
        return None
    lines = sh.linestrings(np.stack([origins[idx], np.broadcast_to(goal, (len(idx), 2))], 1))
    blocked = sh.length(sh.difference(lines, mesh.area))
    for j in idx[(blocked >= 0.65) & (blocked <= 2.5)][:96]:
        a = origins[j]
        stats = obstruction(mesh, a, goal)
        if not stats or not (
            0.20 <= stats["depth_m"] <= 0.85
            and 0.65 <= stats["entry_m"] <= 3.0
            and radius[j] - stats["exit_m"] > 0.38
        ):
            continue
        route = mesh.shortest_path(a, goal, max_length=5.6 + 1e-8)
        if len(route) < 2:
            continue
        length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum())
        offset = float(sh.distance(sh.points(route), sh.LineString([a, goal])).max())
        if not (radius[j] + 0.035 <= length <= 5.6 and 0.35 <= offset <= 1.35):
            continue
        return {
            **make_start(task, a, yaw[j]),
            "geometry": {
                k: round(float(v), 5)
                for k, v in {**stats, "shortest_m": length, "detour_m": offset}.items()
            },
        }
    return None


def generate(nav: Path, out: Path) -> None:
    """Verify the official benchmark and packed demonstrations before constructing stress tests."""
    source = nav / "refs/ScaleNav"
    b = load_benchmark(source)
    data = nav / "data/interior"
    pack = nav / "data/full/pack"
    episodes = load_episodes(source, instructions="diverse")
    rows = json.loads((pack / "manifest.json").read_text())["episodes"]
    splits = {"train": set(), "val": set(), "test": {t["scene_id"] for t in b["episodes"]}}
    captions = {"train": set(), "val": set(), "test": {e["instruction"] for e in b["episodes"]}}
    train = []
    for row, ep in zip(rows, episodes, strict=True):
        if (row["key"], row["scene"], row["split"]) != (ep.episode_id, ep.scene_id, ep.split):
            raise ValueError("Stale ScaleNav pack")
        splits[ep.split].add(ep.scene_id)
        if ep.split == "train":
            train.append(describe(ep))
            if not train[-1]["keep"]:
                continue
        captions[ep.split].update([row["instruction"], ep.instruction])
    if any(
        splits[k] & splits[j] for k, j in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("Scene overlap across splits")
    previous = json.loads(MANIFEST.read_text()) + json.loads(
        MANIFEST.with_name("resampled.json").read_text()
    )
    cases = []
    cache = {}
    for t in sorted(b["episodes"], key=lambda t: (t["scene_id"], t["episode_id"])):
        if t["target_mode"] == "doorway" or "door" in t.get("target_label", "").lower():
            continue
        name = t["scene_id"]
        if name not in cache:
            mesh_file = data / "navmeshes" / (name + ".navmesh")
            labels_file = data / "labels" / (name + ".json")
            verify_file(mesh_file, b["assets"][name]["navmesh"])
            verify_file(labels_file, b["assets"][name]["labels.json"])
            cache[name] = (
                NavMesh(mesh_file),
                {str(x["ins_id"]): x for x in json.loads(labels_file.read_text())},
            )
        mesh, labels = cache[name]
        obj = labels[str(t["target_instance_id"])]
        target = np.mean([[v["x"], -v["y"]] for v in obj["bounding_box"]], 0)
        exclude = [
            np.asarray(x["start_xyz"])[[0, 2]] for x in previous + cases if x["scene"] == name
        ]
        exclude.extend(
            np.asarray(x["start_xyz"])[[0, 2]] for x in b["episodes"] if x["scene_id"] == name
        )
        candidate = sample(mesh, t, target, exclude)
        if candidate:
            eid = t["episode_id"]
            cases.append(
                dict(
                    id=f"{name}-{eid}-field",
                    scene=name,
                    episode=eid,
                    category=t["target_label"],
                    mode=t["target_mode"],
                    **candidate,
                )
            )
    if not cases:
        raise ValueError("Empty suite")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "cases.json"
    path.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n")
    audit = dict(
        short=summary(train),
        short_scenes=sorted({t["scene"] for t in train if t["keep"]}),
        pre_mirror_strings={k: len(v) for k, v in captions.items()},
        pre_mirror_exact_overlap={
            k + "_" + j: len(captions[k] & captions[j])
            for k, j in (("train", "val"), ("train", "test"), ("val", "test"))
        },
        scenes={k: sorted(names) for k, names in splits.items()},
        original=len(b["episodes"]),
        blocked=len(cases),
        blocked_scenes=len({x["scene"] for x in cases}),
        cases_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (out / "membership.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        {k: len(v) for k, v in splits.items()}, audit["short"], len(cases), audit["blocked_scenes"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nav", type=Path, default=Path("/nav"))
    parser.add_argument("--out", type=Path, default=Path("/nav/runs/field"))
    args = parser.parse_args()
    generate(args.nav, args.out)
