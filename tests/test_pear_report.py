"""Small test-only flights. No simulator, renderer, or model required."""

import hashlib
import json

import numpy as np
import pytest

from aer_pear.control import Motion
from aer_pear.report import _compare, build_report, main
from scale_nav.geometry import advance, realized


def _task(key, split="val"):
    scene = key[0]
    paired = scene == "A"
    return {
        "id": key,
        "scene_id": scene,
        "split": split,
        "instruction": "Fly to " + key,
        "goal_xyz": [2, 0, -1 if key == "A2" else 1],
        "start_xyz": [0, 0, 0],
        "start_quat_wxyz": [0.5**0.5, 0, -(0.5**0.5), 0],
        "cam_height_m": 0.35,
        "hfov_deg": 90,
        "cam_pitch_deg": 0,
        "cam_forward_m": 0.18,
        "target_mode": "doorway" if split == "test" else "object",
        "target_instance_id": key,
        "geodesic_m": 2.5,
        "straight": not paired,
        "blocked": paired,
        "strict": key == "A1",
        "pair": "A-p" if paired else None,
        "side_cue": scene == "B",
    }


def _flight(row, codes, end):
    poses = [[0, 0, 0.35, 0]]
    turns, commands = [], []
    for i, code in enumerate(codes):
        turns.append(
            {
                "code": code,
                "start": len(commands),
                "latency_ms": 2 + i,
                "probs": np.eye(10)[code].tolist(),
                "stop_prob": float(code == 0),
                "batch": 1,
            }
        )
        motion = Motion(code, guard=False)
        while (cmd := motion.command(None)) is not None and len(commands) < 100:
            pose = advance(poses[-1], cmd)
            delta = realized(np.array(poses[-1]), pose)
            motion.observe(delta)
            poses.append(pose.tolist())
            commands.append(
                {
                    "issued_action3": cmd.tolist(),
                    "realized_delta3": delta.tolist(),
                    "collision_tick": None,
                    "collision_tick_fraction": None,
                }
            )
            if end == "collision":
                commands[-1].update(collision_tick=80, collision_tick_fraction=0.25)
                break

    dist = 0.9 if len(commands) > 2 else 3.0
    success = dist < 1.25 and end == "model_stop"
    semantic = {"contract_success": dist < 1.25, "target_mode": row["target_mode"]}
    if row["target_mode"] == "doorway":
        semantic.update(point_radius_m=1.25, point_distance_m=dist)
    else:
        semantic.update(
            target_mode="object",
            target_footprint_max_distance_m=1.25,
            robot_footprint_distance_m=dist,
            robot_footprint_body_radius_m=0.25,
            robot_footprint_body_offset_m=0.18,
            agent_center_to_target_footprint_distance_m=dist + 0.3,
        )
    path = float(np.linalg.norm(np.diff(np.array(poses)[:, :2], axis=0), axis=1).sum())
    ref = row["geodesic_m"]
    return turns, {
        "case_id": row["id"],
        "scene": row["scene_id"],
        "termination": end,
        "floor_y_m": 0,
        "poses": poses,
        "commands": commands,
        "path_length_m": path,
        "elapsed_s": 79.25 / 500 if end == "collision" else len(commands) / 4,
        "metrics": {
            "success": success,
            "spl": success * ref / max(ref, path),
            "reference_distance_m": ref,
            "final_distance_m": dist,
            "semantic": semantic,
        },
    }


@pytest.fixture
def data(tmp_path):
    tasks = tmp_path / "tasks.json"
    rows = [_task("A1"), _task("A2"), _task("B1"), _task("C1", "novel"), _task("D1", "test")]
    tasks.write_text(json.dumps(rows))
    runs = {}
    for name, choices in {
        "pear": [[2, 4, 4, 0], [6, 4, 0], [4], [8] * 10, [0]],
        "bc": [[0], [0], [4, 4, 0], [1] * 8, [4, 4, 0]],
    }.items():
        folder = tmp_path / name
        folder.mkdir()
        runs[name] = folder
        for task, codes in zip(rows, choices, strict=True):
            end = {0: "model_stop", 8: "turn_limit", 4: "collision", 1: "max_steps"}[codes[-1]]
            turns, flight = _flight(task, codes, end)
            rec = {
                "id": task["id"],
                "model": name,
                "config": {"limit": 10, "batch": 2, "guard": False},
                "tasks_sha256": hashlib.sha256(tasks.read_bytes()).hexdigest(),
                "initial_sha256": hashlib.sha256(task["scene_id"].encode()).hexdigest(),
                "checkpoint_sha256": "e" * 64 if name == "pear" else None,
                "flight": flight,
                "turns": turns,
            }
            (folder / (task["id"] + ".json")).write_text(json.dumps(rec))
    return tasks, runs


def test_cli_and_bootstrap(data, tmp_path):
    tasks, runs = data
    out = tmp_path / "stats.json"
    args = [
        "--tasks",
        str(tasks),
        "--runs",
        *(f"{k}={v}" for k, v in runs.items()),
        "--out",
        str(out),
        "--draws",
        "1000",
        "--panels",
        "val",
        "novel",
        "test",
    ]
    main(args)
    raw = out.read_bytes()
    main(args)
    assert raw == out.read_bytes()
    report = json.loads(raw)
    val = report["splits"]["val"]
    assert report["primary"] == "pear" and val["complete"] and val["rooms"] == 2
    assert val["by_room"]["A"] == {"n": 2, "successes": {"pear": 2, "bc": 0}}
    assert val["by_mode"]["object"]["n"] == 3
    assert val["scores"]["pear"]["success_rate"] == pytest.approx(2 / 3, abs=1e-6)
    assert val["scores"]["pear"]["spl"] == pytest.approx((2.5 / 3.15 + 1) / 3, abs=1e-6)
    assert val["scores"]["pear"]["latency_ms"]["n"] == 8
    assert val["scores"]["pear"]["termination"]["collision"] == 1
    assert val["scores"]["bc"]["false_stops"] == 2
    # Room A contributes two wins. Room B contributes one loss.
    delta = val["delta"]["bc"]
    assert delta["success_pp"] == {"diff": 33.333333, "ci95": [-100.0, 100.0]}
    assert delta["outcomes"] == {"both": 0, "primary_only": 2, "baseline_only": 1, "neither": 0}
    assert delta["different_first"] == 2
    assert val["slices"]["straight"]["delta"]["bc"]["success_pp"]["ci95"] is None
    assert val["slices"]["strict"]["n"] == 1 and val["slices"]["blocked"]["n"] == 2
    assert val["slices"]["no_side_cue"]["n"] == 2
    pairs = val["pairs"]["no_side_cue"]
    assert pairs["n"] == 1 and pairs["scores"]["pear"]["both"] == 1
    assert pairs["scores"]["bc"]["neither"] == 1
    assert pairs["delta"]["bc"]["different_first_pp"]["diff"] == 100
    novel = report["splits"]["novel"]["scores"]
    assert (
        novel["bc"]["termination"]["max_steps"] == novel["pear"]["termination"]["turn_limit"] == 1
    )
    assert report["splits"]["test"]["scores"]["pear"]["false_stops"] == 1


def test_subset(data):
    tasks, runs = data
    (runs["bc"] / "A1.json").unlink()
    with pytest.raises(ValueError, match="ID set"):
        build_report(tasks, runs)
    (runs["pear"] / "A1.json").unlink()
    with pytest.raises(ValueError, match="ID set"):
        build_report(tasks, runs, ["val", "novel", "test"])
    val = build_report(tasks, runs, draws=20)["splits"]["val"]
    assert not val["complete"] and val["n"] == 2 and val["total"] == 3
    assert val["pairs"]["incomplete"] == 1 and val["pairs"]["all"]["n"] == 0


def test_center_stop_radius_and_unchanged_doorways(data):
    manifest, runs = data
    tasks = json.loads(manifest.read_bytes())
    tasks[1]["target_mode"] = "near"
    manifest.write_text(json.dumps(tasks))
    for method, folder in runs.items():
        for f in folder.glob("*.json"):
            rec = json.loads(f.read_text())
            rec["tasks_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            metrics = rec["flight"]["metrics"]
            sem = metrics["semantic"]
            if method == "pear" and f.stem in {"A1", "A2"}:
                sem["agent_center_to_target_footprint_distance_m"] = (
                    1.25 if f.stem == "A1" else 1.25001
                )
            if method == "pear" and f.stem == "D1":
                # The strict doorway inequality must still reject exactly 1.25 m.
                metrics["final_distance_m"] = sem["point_distance_m"] = 1.25
            f.write_text(json.dumps(rec))
    splits = build_report(manifest, runs, draws=100)["splits"]
    val = splits["val"]
    center = val["by_center"]
    assert val["scores"]["pear"]["successes"] == 2
    assert center["n"] == 3 and center["doorways"] == 0 and center["radius_m"] == 1.25
    assert center["scores"]["pear"] == {
        "original_successes": 2,
        "successes": 1,
        "lost": 1,
        "lost_pp": 33.333333,
        "success_rate": 0.333333,
    }
    assert center["delta"]["bc"]["success_pp"]["diff"] == 0
    door = splits["test"]["by_center"]
    assert door["doorways"] == 1 and door["scores"]["pear"]["successes"] == 0
    assert door["scores"]["bc"]["successes"] == 1 and door["scores"]["bc"]["lost"] == 0
    # The timed-out flight ends within range but never issues STOP.
    assert splits["novel"]["by_center"]["scores"]["pear"]["successes"] == 0


def test_missing_center_distance_rejected(data):
    tasks, runs = data
    f = runs["pear"] / "A1.json"
    rec = json.loads(f.read_text())
    del rec["flight"]["metrics"]["semantic"]["agent_center_to_target_footprint_distance_m"]
    f.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="A1.json"):
        build_report(tasks, runs)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("model",), "bogus"),
        (("config", "batch"), 3),
        (("checkpoint_sha256",), None),
        (("initial_sha256",), "d" * 64),
        (("tasks_sha256",), "0" * 64),
        (("id",), "A1"),
        (("turns", 0, "start"), 1),
        (("turns", 1, "code"), 0),
        (("turns", 0, "latency_ms"), -5),
        (("turns", 0, "probs"), np.eye(10)[4].tolist()),
        (("flight", "poses", 0, 0), 1),
        (("flight", "path_length_m"), 0.1),
        (("flight", "elapsed_s"), 5),
        (("flight", "metrics", "success"), False),
        (("flight", "metrics", "semantic", "target_footprint_max_distance_m"), 2.0),
        (("flight", "metrics", "spl"), 0.5),
        (("flight", "metrics", "semantic", "robot_footprint_distance_m"), 3),
        (("flight", "metrics", "semantic", "agent_center_to_target_footprint_distance_m"), 1.4),
        (("flight", "metrics", "semantic", "agent_center_to_target_footprint_distance_m"), None),
        (("flight", "commands", 0, "collision_tick"), 1),
        (("flight", "commands", 0, "realized_delta3", 1), 0.3),
    ],
)
def test_reject_corrupt_flights(data, path, value):
    tasks, runs = data
    f = runs["pear"] / "A2.json"
    rec = json.loads(f.read_text())
    node = rec
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    f.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="A2.json"):
        build_report(tasks, runs)


def test_reject_room_leak_and_duplicate_ids(data):
    tasks, runs = data
    rows = json.loads(tasks.read_text())
    tasks.write_text(json.dumps(rows + rows[:1]))
    with pytest.raises(ValueError, match="Duplicate"):
        build_report(tasks, runs)
    rows[-1]["scene_id"] = "B"
    tasks.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="leakage"):
        build_report(tasks, runs)


def test_cluster_sampling_keeps_paired_flips_together():
    # Every room contains one win and one loss. Randomly resampling tasks
    # independently, or sampling each model separately, would widen this CI.
    values = np.array([[1.0], [0.0]] * 4)
    groups = {"pear": values, "bc": 1 - values, "zero": np.zeros_like(values)}
    delta = _compare(groups, ["success_rate"], list("aabbccdd"), 1000, 231)["delta"]
    assert delta["bc"]["success_pp"] == {"diff": 0, "ci95": [0, 0]}
    assert delta["zero"]["success_pp"] == {"diff": 50, "ci95": [50, 50]}


def test_only_one_target_and_mixed_side_cue(data):
    manifest, runs = data
    rows = json.loads(manifest.read_text())
    rows[0]["side_cue"] = True
    manifest.write_text(json.dumps(rows))
    for folder in runs.values():
        for f in folder.glob("*.json"):
            record = json.loads(f.read_text())
            record["tasks_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            if f.stem == "A1":
                record["turns"], record["flight"] = _flight(rows[0], [0], "model_stop")
            f.write_text(json.dumps(record))
    pairs = build_report(manifest, runs, draws=50)["splits"]["val"]["pairs"]
    assert pairs["all"]["scores"]["pear"]["only_one"] == 1
    assert pairs["no_side_cue"]["n"] == 0


def test_mismatched_initial_image_across_runs(data):
    tasks, runs = data
    f = runs["bc"] / "C1.json"
    record = json.loads(f.read_text())
    record["initial_sha256"] = "1" * 64
    f.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="initial images"):
        build_report(tasks, runs)


def test_pair_panel_must_be_complete(data):
    tasks, runs = data
    for path in runs["bc"].glob("*.json"):
        if path.stem not in {"A1", "A2"}:
            path.unlink()
    panels = ["val", "novel", "test"]
    pair = build_report(tasks, runs, panels, pairs_only=True, draws=10)
    assert pair["splits"]["val"]["n"] == 2
    assert pair["splits"]["val"]["by_center"]["n"] == 2
    (runs["bc"] / "A2.json").unlink()
    with pytest.raises(ValueError, match="ID set mismatch"):
        build_report(tasks, runs, panels, pairs_only=True, draws=10)


def test_movie_checks_manifest(data):
    from aer_pear.movie import _record

    tasks, runs = data
    row = json.loads(tasks.read_text())[0]
    path = runs["pear"] / "A1.json"
    with pytest.raises(ValueError, match="Unmatched"):
        _record(path, row, "f" * 64)
    flight = _record(path, row, hashlib.sha256(tasks.read_bytes()).hexdigest())
    assert flight["initial_sha256"] == hashlib.sha256(b"A").hexdigest()
    assert not flight["stop_bias"]
