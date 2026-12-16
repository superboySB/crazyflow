"""Run the released ScaleNav teacher over the same full dynamics protocol as the students.

Launch one scripts/serve_teacher.py per shard, each on a separate port. Start
one invocation per URL and use --merge when all shards have finished.
"""

import argparse
import json
from itertools import groupby
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

import numpy as np

from scale_nav import media
from scale_nav.evaluate import Teacher
from scale_nav.rollout import Start, rollout, score
from scale_nav.teacher import EVAL_STOP, episode_seed
from scale_nav.video import Video
from scripts.evaluate_full import (
    key,
    load_scene,
    make_flight,
    publish,
    save,
    split,
    statistics,
    tasks_for_run,
)
from scripts.replay_full import sha256


def check(row, task, max_steps, video):
    scene, eid = key(task)
    n, reason = row["steps"], row["termination"]
    metrics = row["metrics"]
    if (
        (row["scene"], row["episode"], row["policy"]) != (scene, eid, "teacher")
        or row["instruction"] != task["instruction"]
        or row["mode"] != "state_dynamics"
        or not row["stabilized_virtual_camera"]
        or row["seed"] != episode_seed(scene, eid)
        or not 0 <= n <= max_steps
        or (reason == "max_steps" and n != max_steps)
        or reason not in {"collision", "max_steps", "model_stop", "model_stop_after_action"}
        or len(row["poses"]) != n + 1
        or len(row["commands"]) != n
        or (metrics["success"] and not reason.startswith("model_stop"))
        or not 0 <= metrics["spl"] <= float(metrics["success"])
        or row["video_sha256"] != sha256(video)
    ):
        raise ValueError(f"Inconsistent teacher result for {scene}/{eid}")


def run_one(task, policy, camera, mesh, flight, max_steps, video):
    scene, eid = key(task)
    start = Start(
        task["start_xyz"],
        task["start_quat_wxyz"],
        task["cam_forward_m"],
        task["hfov_deg"],
        task["instruction"],
        task["cam_pitch_deg"],
    )
    temporary = video.with_suffix(".partial.mp4")
    with media.writer(temporary) as writer:
        overlay = Video(writer, mesh, np.asarray(task["goal_xyz"])[[0, 2]], start.instruction)
        result = rollout(
            start, policy, camera, mesh, flight, episode_seed(scene, eid), max_steps, overlay
        )
    metrics = score(task, result, mesh)
    temporary.replace(video)
    return {
        "scene": scene,
        "episode": eid,
        "instruction": start.instruction,
        "policy": "teacher",
        "metrics": metrics,
        "video_sha256": sha256(video),
        **result,
    }


def prepare(folder, url, config):
    with urlopen(url.rstrip("/") + "/health", timeout=15) as stream:
        health = json.load(stream)
    contract = health["deploy_contract"]
    if not health["ok"] or health["timestep_protocol"] != 1:
        raise ValueError("Teacher unavailable or incompatible")
    if contract["num_video_frames"] != 9 or contract["action_dim"] != 3:
        raise ValueError("Unexpected ScaleNav deployment contract")
    info = {"protocol": config, "deploy_contract": contract, "url": url}
    path = folder / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != info:
            raise ValueError(f"Incompatible resume settings at {path}")
    elif (folder / "records").exists():
        raise FileNotFoundError(path)
    else:
        save(path, info)
    for subdir in ("records", "videos"):
        (folder / subdir).mkdir(exist_ok=True)
    return Teacher(url)


def process(args, tasks, shard, config):
    """Write a marker after scoring and video publication. Resume only complete episodes."""
    folder = args.output / f"shard-{shard}"
    folder.mkdir(parents=True, exist_ok=True)
    if args.merge:
        saved = json.loads((folder / "config.json").read_text())
        if saved["protocol"] != config:
            raise ValueError(f"Incompatible shard {shard}")
    else:
        policy = prepare(folder, args.url, config)
    rows = []
    flight = None
    for scene, batch in groupby(tasks, key=lambda t: t["scene_id"]):
        camera = mesh = None
        for task in batch:
            stem = "__".join(key(task))
            record = folder / "records" / (stem + ".json")
            video = folder / "videos" / (stem + ".mp4")
            if args.merge or record.exists():
                row = json.loads(record.read_text())
                check(row, task, args.max_steps, video)
            else:
                start = monotonic()
                if flight is None:
                    flight = make_flight()
                if camera is None:
                    camera, mesh = load_scene(args.data, scene)
                row = run_one(task, policy, camera, mesh, flight, args.max_steps, video)
                check(row, task, args.max_steps, video)
                save(record, row)
                print(
                    f"{len(rows) + 1}/{len(tasks)} {stem} {row['steps']} steps "
                    f"{row['termination']} {monotonic() - start:.2f}s",
                    flush=True,
                )
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--url", help="Exclusive ScaleNav server for this shard")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards <= 45 or args.max_steps < 1:
        parser.error("Invalid shard or horizon")
    if args.merge == bool(args.url):
        parser.error("Specify exactly one of --url or --merge")
    args.videos = 157
    tasks, _ = tasks_for_run(args)
    config = {
        "mode": "dynamics",
        "stabilized_virtual_camera": True,
        "max_steps": args.max_steps,
        "evaluation_stop": EVAL_STOP,
        "require_model_stop": True,
        "shards": args.shards,
    }
    if args.merge:
        rows = [
            row
            for shard in range(args.shards)
            for row in process(args, split(tasks, shard, args.shards), shard, config)
        ]
        folder = args.output
    else:
        rows = process(args, tasks, args.shard, config)
        folder = args.output / f"shard-{args.shard}"
    rows.sort(key=lambda row: (row["scene"], row["episode"]))
    if [(r["scene"], r["episode"]) for r in rows] != list(map(key, tasks)):
        raise ValueError("Unexpected task coverage")
    metrics = statistics(rows)
    metrics["model_stops"] = sum(r["termination"].startswith("model_stop") for r in rows)
    report = {
        "backend": "crazyflow_splax_planar_navmesh",
        "benchmark": "habitatgs_ln",
        "scope": "full" if args.merge else "shard",
        "scenes": len({t["scene_id"] for t in tasks}),
        "episodes": len(tasks),
        "protocol": config,
        "policies": {"teacher": metrics},
    }
    publish(folder / "episode_results.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    save(folder / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
