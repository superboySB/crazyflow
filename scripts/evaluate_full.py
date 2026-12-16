"""Evaluate every HabitatGS-LN episode, sharing a camera per scene across students."""

import argparse
import json
import re
from collections import Counter
from contextlib import nullcontext
from http.client import HTTPConnection
from itertools import groupby
from pathlib import Path

import numpy as np

from scale_nav import media
from scale_nav.data import load_benchmark, load_episodes
from scale_nav.evaluate import available_tasks
from scale_nav.navmesh import NavMesh
from scale_nav.rollout import Start, rollout, score
from scale_nav.student_client import StudentClient
from scale_nav.teacher import episode_seed
from scale_nav.video import Video


def publish(path, content):
    temp = path.with_name(path.name + ".partial")
    temp.write_text(content)
    temp.replace(path)


def save(path, data):
    publish(path, json.dumps(data, allow_nan=False, indent=2) + "\n")


def key(task):
    return task["scene_id"], task["episode_id"]


def split(rows, shard, shards):
    scenes = sorted({task["scene_id"] for task in rows})[shard::shards]
    return [task for task in rows if task["scene_id"] in scenes]


def tasks_for_run(args):
    benchmark = load_benchmark(args.source)
    episodes = sorted(benchmark["episodes"], key=key)
    scenes = {e["scene_id"] for e in episodes}
    if len(episodes) != 157 or len(scenes) != 45:
        raise ValueError("Expected all 157 HabitatGS-LN episodes in 45 scenes")
    overlap = {ep.scene_id for ep in load_episodes(args.source)} & scenes
    if overlap:
        raise ValueError(f"Test scenes overlap demonstrations: {sorted(overlap)}")
    selected = episodes if args.merge else split(episodes, args.shard, args.shards)
    # Require the entire asset triplet even for scenes containing only doorway targets.
    for scene in sorted({r["scene_id"] for r in selected}):
        for folder, suffix in (("labels", "json"), ("scenes", "gs.ply"), ("navmeshes", "navmesh")):
            path = args.data / folder / f"{scene}.{suffix}"
            if not path.is_file():
                raise FileNotFoundError(path)
    tasks, missing = available_tasks({**benchmark, "episodes": selected}, args.data)
    if (
        missing
        or list(map(key, tasks)) != list(map(key, selected))
        or any("target_contract" not in task for task in tasks)
    ):
        raise ValueError(f"Missing or unscorable benchmark tasks: {missing[:3]}")
    return tasks, {key(e) for e in episodes[: args.videos]}


def policy_urls(specs):
    urls = {}
    for item in specs:
        name, _, url = item.partition("=")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or not url or name in urls:
            raise ValueError(
                "Expected a unique policy name and URL, e.g. nav0=http://127.0.0.1:8660"
            )
        urls[name] = url
    return urls


def check_row(row, identity, config):
    expected_mode = "state_dynamics" if config["mode"] == "dynamics" else "planar_kinematic"
    n = row["steps"]
    stop = row["termination"] == "model_stop"
    streak = 0
    for i, p in enumerate(row["stop_probabilities"]):
        if not 0 <= p <= 1:
            raise ValueError(f"Invalid STOP probability for {identity}")
        streak = streak + 1 if p >= config["stop_threshold"] else 0
        if (streak >= config["stop_confirmations"]) != (stop and i == n):
            raise ValueError(f"STOP confirmation mismatch for {identity}")
    if (
        (row["scene"], row["episode"], row["policy"]) != identity
        or row["mode"] != expected_mode
        or row["seed"] != episode_seed(*identity[:2])
        or row["termination"] not in ("collision", "model_stop", "max_steps")
        or not 0 <= n <= config["max_steps"]
        or (row["termination"] == "max_steps" and n != config["max_steps"])
        or len(row["poses"]) != n + 1
        or len(row["commands"]) != n
        or len(row["stop_probabilities"]) != n + int(stop)
        or (row["metrics"]["success"] and not stop)
        or not 0 <= row["metrics"]["spl"] <= float(row["metrics"]["success"])
    ):
        raise ValueError(f"Inconsistent rollout for {identity}")


def run_one(task, name, policy, camera, mesh, flight, max_steps, video):
    scene, eid = key(task)
    start = Start(
        task["start_xyz"],
        task["start_quat_wxyz"],
        task["cam_forward_m"],
        task["hfov_deg"],
        task["instruction"],
        task["cam_pitch_deg"],
    )
    with media.writer(video) if video else nullcontext() as writer:
        overlay = None
        if writer:
            overlay = Video(writer, mesh, np.asarray(task["goal_xyz"])[[0, 2]], start.instruction)
        result = rollout(
            start, policy, camera, mesh, flight, episode_seed(scene, eid), max_steps, overlay
        )
    return dict(
        scene=scene,
        episode=eid,
        policy=name,
        instruction=start.instruction,
        stop_probabilities=list(policy.stop_probabilities),
        metrics=score(task, result, mesh),
        **result,
    )


def load_scene(root, scene):
    from scale_nav.render import Camera

    return Camera(root / "scenes" / f"{scene}.gs.ply"), NavMesh(
        root / "navmeshes" / f"{scene}.navmesh"
    )


def make_flight():
    from scale_nav.flight import Flight

    return Flight()


def verify_service(folder, name, client):
    """Bind every shard to the same validation-selected model and benchmark text split."""
    selection = json.loads((folder / name / "selected.json").read_text())
    conn = HTTPConnection("127.0.0.1", client.port, timeout=30)
    try:
        conn.request("GET", "/health")
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Service not ready for {name}")
        metadata = json.load(response)
    finally:
        conn.close()
    expected = {
        "kind": name,
        "variant": selection["variant"],
        "seed": selection["seed"],
        "epoch": selection["epoch"],
        "checkpoint_sha256": selection["sha256"],
        "text_split": "benchmark",
        "ok": True,
    }
    if any(metadata.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected service or checkpoint for {name}")
    return selection["sha256"]


def run(args, tasks, videos, folder):
    urls = policy_urls(args.policy)
    clients = {
        name: StudentClient(url, args.stop_threshold, args.stop_confirmations)
        for name, url in urls.items()
    }
    config = {
        "mode": args.mode,
        "max_steps": args.max_steps,
        "stop_threshold": args.stop_threshold,
        "stop_confirmations": args.stop_confirmations,
        "videos": args.videos,
        "policies": sorted(urls),
        "shards": args.shards,
    }
    if args.binary:
        for policy in clients.values():
            policy.binary = True
    if args.checkpoints:
        config["checkpoint_sha256"] = {
            name: verify_service(args.checkpoints, name, client) for name, client in clients.items()
        }
    config_path = folder / "config.json"
    run_info = {"shard": args.shard, "urls": urls, "protocol": config}
    if config_path.exists():
        if json.loads(config_path.read_text()) != run_info:
            raise ValueError(f"Resume settings differ from {config_path}")
    elif (folder / "records").exists():
        raise FileNotFoundError(config_path)
    else:
        save(config_path, run_info)

    records = folder / "records"
    records.mkdir(exist_ok=True)
    if videos:
        (folder / "videos").mkdir(exist_ok=True)
    flight = None
    rows = []
    for scene, batch in groupby(tasks, key=lambda t: t["scene_id"]):
        camera = mesh = None
        for task in batch:
            for name, policy in clients.items():
                identity = (*key(task), name)
                stem = "__".join(identity)
                record = records / (stem + ".json")
                video = folder / "videos" / (stem + ".mp4") if key(task) in videos else None
                if record.is_file():
                    row = json.loads(record.read_text())
                    if video and not video.is_file():
                        raise FileNotFoundError(video)
                    check_row(row, identity, config)
                else:
                    if camera is None:
                        camera, mesh = load_scene(args.data, scene)
                        if flight is None and args.mode == "dynamics":
                            flight = make_flight()
                    row = run_one(task, name, policy, camera, mesh, flight, args.max_steps, video)
                    check_row(row, identity, config)
                    # The atomic record is the resume point. An interrupted episode is rerun.
                    save(record, row)
                    print(
                        stem,
                        row["termination"],
                        row["steps"],
                        row["metrics"]["success"],
                        flush=True,
                    )
                rows.append(row)
        del camera, mesh
    return config, rows


def verify_rows(rows, tasks, config):
    expected = {(*key(t), name): t["instruction"] for t in tasks for name in config["policies"]}
    for row in rows:
        identity = row["scene"], row["episode"], row["policy"]
        if identity not in expected:
            raise ValueError(f"Duplicate or unexpected result: {identity}")
        if expected.pop(identity) != row["instruction"]:
            raise ValueError(f"Instruction mismatch for {identity}")
        check_row(row, identity, config)
    if expected:
        raise ValueError(f"Missing {len(expected)} results, including {min(expected)}")


def merge(args, tasks):
    combined = []
    config = None
    for shard in range(args.shards):
        folder = args.output / f"shard-{shard}"
        run_info = json.loads((folder / "config.json").read_text())
        current = run_info["protocol"]
        if (
            not current["policies"]
            or sorted(run_info["urls"]) != current["policies"]
            or run_info["shard"] != shard
            or current["shards"] != args.shards
            or (config is not None and config != current)
        ):
            raise ValueError(f"Incompatible shard {shard}")
        config = current
        with (folder / "episode_results.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream]
        verify_rows(rows, split(tasks, shard, args.shards), config)
        combined.extend(rows)
    return config, combined


def statistics(rows):
    stop = Counter(row["termination"] for row in rows)
    successes = sum(bool(row["metrics"]["success"]) for row in rows)
    return {
        "episodes": len(rows),
        "successes": successes,
        "sr": successes / len(rows),
        "spl": float(np.mean([row["metrics"]["spl"] for row in rows])),
        "terminations": dict(stop),
        "collisions": stop["collision"],
        "model_stops": stop["model_stop"],
        "steps": sum(row["steps"] for row in rows),
        "clipped_steps": sum(row["clipped_steps"] for row in rows),
        "max_height_error_m": max(row["max_height_error_m"] for row in rows),
        "mean_final_distance_m": float(
            np.mean([row["metrics"]["final_distance_m"] for row in rows])
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "data", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--policy", action="append", metavar="NAME=URL")
    parser.add_argument("--mode", choices=("dynamics", "kinematic"), default="dynamics")
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    parser.add_argument("--stop-confirmations", type=int, default=2)
    parser.add_argument("--videos", type=int, default=0, help="First N global tasks per policy")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--checkpoints", type=Path, help="Check /health against NAME/selected.json")
    parser.add_argument(
        "--binary", action="store_true", help="Use the raw RGB transport in serve_full"
    )
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.shards <= 45 or args.max_steps < 1 or args.videos < 0:
        parser.error("Expected 0 <= shard < shards <= 45, positive steps and nonnegative videos")
    if args.merge and (args.shards == 1 or args.policy):
        parser.error("Use --merge with --shards >= 2 and no --policy")
    if not args.merge and not args.policy:
        parser.error("Supply at least one --policy NAME=URL")
    if args.shards > 1 and (args.output / "config.json").exists():
        parser.error("A single-shard run already exists here")
    if args.shards == 1 and (args.output / "shard-0").exists():
        parser.error("A multi-shard run already exists here")
    tasks, videos = tasks_for_run(args)
    folder = args.output
    partial = not args.merge and args.shards > 1
    if partial:
        folder = folder / f"shard-{args.shard}"
    folder.mkdir(exist_ok=True, parents=True)
    config, rows = merge(args, tasks) if args.merge else run(args, tasks, videos, folder)
    verify_rows(rows, tasks, config)
    rows.sort(key=lambda r: (r["scene"], r["episode"], r["policy"]))
    report = {
        "backend": "crazyflow_splax_planar_navmesh",
        "benchmark": "habitatgs_ln",
        "scope": "shard" if partial else "full",
        "shard": args.shard if partial else None,
        "scenes": len({t["scene_id"] for t in tasks}),
        "episodes": len(tasks),
        "protocol": config,
        "policies": {
            name: statistics([row for row in rows if row["policy"] == name])
            for name in config["policies"]
        },
    }
    publish(
        folder / "episode_results.jsonl",
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows),
    )
    save(folder / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
