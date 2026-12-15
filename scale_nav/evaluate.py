"""Evaluate ScaleNav on verified HabitatGS-LN scenes and planar navmeshes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

from . import media
from .data import load_benchmark, prepare_task, verify_file
from .navmesh import NavMesh
from .rollout import Start, rollout, score
from .teacher import Decision, ScaleNavTeacher, episode_seed
from .video import Video


class Teacher(ScaleNavTeacher):
    def act(self, rgb, previous):
        return super().act(rgb)


class Probe:
    """Fixed command solely for checking sensors, flight and episode bookkeeping."""

    def reset(self, instruction, seed):
        self.index = 0

    def act(self, rgb, previous):
        self.index += 1
        return Decision(np.array([0.12, 0.0, 0.0]), False, self.index == 12)


def available_tasks(benchmark, root, allow_unscored=False):
    from awm.habitat_extensions.benchmark import prepare_episode

    skipped = []
    tasks = []
    for scene, rows in groupby(
        sorted(benchmark["episodes"], key=lambda r: r["scene_id"]),
        key=lambda r: r["scene_id"],
    ):
        scene_path = root / "scenes" / f"{scene}.gs.ply"
        nav = root / "navmeshes" / f"{scene}.navmesh"
        labels = root / "labels" / f"{scene}.json"
        assets = benchmark["assets"][scene]
        for p, k in [(scene_path, "gs.ply"), (nav, "navmesh"), (labels, "labels.json")]:
            if p.exists():
                verify_file(p, assets[k])
        for row in rows:
            key = scene + "/" + row["episode_id"]
            missing = [p.name for p in (scene_path, nav) if not p.exists()]
            unlabeled = row["target_mode"] != "doorway" and not labels.exists()
            if unlabeled and not allow_unscored:
                missing.append("labels.json")
            if missing:
                skipped.append({"key": key, "missing": missing})
                continue
            if unlabeled:
                task = dict(row)
                task["start_xyz"] = list(row["start_xyz"])
                task["start_xyz"][1] += row["cam_height_m"]
            else:
                task = prepare_episode(prepare_task(row, labels), "habitatgs_ln")
            tasks.append(task)
    return tasks, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["kinematic", "dynamics"], required=True)
    parser.add_argument("--policy", choices=["teacher", "probe"], default="teacher")
    parser.add_argument("--url", default="http://127.0.0.1:8620")
    parser.add_argument("--subset", choices=["full", "test_subset"], default="full")
    parser.add_argument(
        "--allow-unscored",
        action="store_true",
        help="Run diagnostic rollouts without instance labels",
    )
    parser.add_argument("--episode", help="scene/episode id")
    parser.add_argument("--max-steps", type=int, default=200)
    args = parser.parse_args()
    bench = load_benchmark(args.source, subset=args.subset)
    if args.episode:
        bench["episodes"] = [
            e for e in bench["episodes"] if e["scene_id"] + "/" + e["episode_id"] == args.episode
        ]
        if not bench["episodes"]:
            parser.error("Unknown episode")
    tasks, missing = available_tasks(bench, args.data, args.allow_unscored)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "missing.json").write_text(json.dumps(missing, indent=2) + "\n")
    if not tasks:
        parser.error("No evaluable tasks. See missing.json")
    from .render import Camera

    flight = None
    if args.mode == "dynamics":
        from .flight import Flight

        flight = Flight()
    policy = Probe() if args.policy == "probe" else Teacher(args.url)
    rows = []
    with (args.output / "episode_results.jsonl").open("w") as f:
        for scene, batch in groupby(tasks, key=lambda t: t["scene_id"]):
            camera = Camera(args.data / "scenes" / f"{scene}.gs.ply")
            mesh = NavMesh(args.data / "navmeshes" / f"{scene}.navmesh")
            for task in batch:
                eid = task["episode_id"]
                name = scene + "_" + eid
                start = Start(
                    task["start_xyz"],
                    task["start_quat_wxyz"],
                    task["cam_forward_m"],
                    task["hfov_deg"],
                    task["instruction"],
                    task["cam_pitch_deg"],
                )
                goal = np.array(task["goal_xyz"])[[0, 2]]
                with media.writer(args.output / (name + ".mp4")) as writer:
                    result = rollout(
                        start,
                        policy,
                        camera,
                        mesh,
                        flight,
                        episode_seed(scene, eid),
                        args.max_steps,
                        Video(writer, mesh, goal, start.instruction),
                    )
                metrics = (
                    score(task, result, mesh)
                    if "target_contract" in task and args.policy != "probe"
                    else None
                )
                row = dict(
                    scene=scene,
                    episode=eid,
                    policy=args.policy,
                    metrics=metrics,
                    **result,
                )
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                rows.append(row)
                print(name, result["termination"], result["steps"], metrics, flush=True)
            del camera
    scored = [r["metrics"] for r in rows if r["metrics"] is not None]
    summary = {
        "backend": "crazyflow_splax_planar_navmesh",
        "policy": args.policy,
        "mode": args.mode,
        "protocol": "HabitatGS-LN targets with swept planar collision termination",
        "subset": args.subset,
        "episode": args.episode,
        "max_steps": args.max_steps,
        "terminations": dict(Counter(r["termination"] for r in rows)),
        "clipped_steps": sum(r["clipped_steps"] for r in rows),
        "requested": len(bench["episodes"]),
        "executed": len(rows),
        "scored": len(scored),
        "missing": len(missing),
        "collisions": sum(r["termination"] == "collision" for r in rows),
        "sr": float(np.mean([m["success"] for m in scored])) if scored else None,
        "spl": float(np.mean([m["spl"] for m in scored])) if scored else None,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
