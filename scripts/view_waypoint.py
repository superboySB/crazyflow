"""Build a private offline trajectory comparison from evaluated records. Keep under runs/."""

import argparse
import json
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark, prepare_task
from scale_nav.geometry import heading
from scale_nav.navmesh import NavMesh
from scripts.summarize_waypoint import MODES, SEEDS, lines


def compact(row):
    trace = []
    for i, pose in enumerate(row["poses"]):
        point = [pose[0], -pose[1]]
        if i < len(row["commands"]) and "waypoint" in row["commands"][i]:
            cmd = row["commands"][i]
            wp = pose[:2] + heading(pose[3]) @ cmd["waypoint"]
            intervention = np.max(np.abs(np.subtract(cmd["base"], cmd["model_action3"]))) > 1.0e-6
            point.extend([wp[0], -wp[1], int(intervention), *cmd.get("tof_min_m", [])])
        trace.append([round(float(v), 3) for v in point])
    return [
        int(row["metrics"]["success"]),
        row["termination"],
        round(row["metrics"]["spl"], 3),
        trace,
    ]


def build(args):
    from awm.habitat_extensions.benchmark import prepare_episode

    tasks = {}
    maps = {}
    for e in load_benchmark(args.source)["episodes"]:
        scene = e["scene_id"]
        if scene not in maps:
            mesh = NavMesh(args.data / "navmeshes" / (scene + ".navmesh"))
            maps[scene] = [
                np.round(ring.coords, 3).tolist()
                for poly in mesh.islands
                for ring in [poly.exterior, *poly.interiors]
            ]
        parsed = prepare_episode(
            prepare_task(e, args.data / "labels" / (scene + ".json")), "habitatgs_ln"
        )
        box = parsed["target_contract"].get("semantic_target_footprint_world_xz") or []
        tasks[scene, e["episode_id"]] = {
            "scene": scene,
            "episode": e["episode_id"],
            "goal": e["goal_xyz"][::2],
            "box": box,
            "instruction": e["instruction"],
            "runs": {},
        }

    def add(folder, group):
        for r in lines(folder / "episode_results.jsonl"):
            name = r["policy"]
            if group == "reference" and name != "teacher" and not name.startswith("sig-umt-"):
                continue
            if group == "control":
                name = name.replace("wp", "supervised", 1)
            task = tasks[r["scene"], r["episode"]]
            if task["instruction"] != r["instruction"] or name in task["runs"]:
                raise ValueError("Mismatched task or duplicate")
            task["runs"][name] = compact(r)

    add(args.root / "eval", "main")
    add(args.root / "regression/eval", "control")
    for seed in SEEDS:
        add(args.full / f"eval-{seed}", "reference")
    add(args.full / "teacher", "reference")
    names = {f"{m}-{s}" for m in (*MODES, "supervised", "supervised-net", "sig-umt") for s in SEEDS}
    if len(tasks) != 157 or any(t["runs"].keys() != names | {"teacher"} for t in tasks.values()):
        raise ValueError("Missing task or trial")
    payload = {"tasks": [tasks[k] for k in sorted(tasks)], "maps": maps}
    template = Path(__file__).with_name("waypoint_view.html").read_text()
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    (args.root / "compare.html").write_text(template.replace("__TRIALS__", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "data", "root", "full"):
        p.add_argument("--" + k, type=Path, required=True)
    build(p.parse_args())
