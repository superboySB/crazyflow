"""Offline STOP attribution at observed decisions, without changing the flown path.

ever_stoppable counts episodes with a successful hypothetical STOP at any
turn.start. missed_stop counts these episodes minus actual successes. A late
successful STOP is not a miss. The first probability takes one observation per
eligible episode. Interior ticks and post-action timeout or crash poses never
create decisions. These aggregates are for diagnosis only, not training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aer_pear.assets import LABELS
from aer_pear.report import PANELS, _check, _compare, _hash, _load, _r, _tasks
from scale_nav.data import load_benchmark, prepare_task, verify_file
from scale_nav.geometry import to_habitat
from scale_nav.navmesh import NavMesh
from scale_nav.rollout import xz

# Time of the first legal STOP opportunity, in 4 Hz ticks. A policy that
# stopped far from the goal cannot gain an opportunity by waiting.
HORIZONS = (5, 10, 15, 20, 25)


@dataclass(frozen=True)
class Arrival:
    success: bool
    end: str
    first_prob: float | None
    first_stop: bool
    opportunities: int
    first_tick: int | None

    def reached_by(self, seconds):
        return self.first_tick is not None and self.first_tick <= 4 * seconds


def _can_stop(task, mesh, pose, floor):
    from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal

    xyz, yaw = to_habitat(pose)
    xyz[1] += floor
    distance = None
    if task["target_mode"] == "doorway":
        goal = np.asarray(task["goal_xyz"])[[0, 2]]
        distance = mesh.distance(mesh.snap(xz(pose)), goal)
    return evaluate_semantic_goal(
        xyz, yaw, task, fallback_radius_m=1.25, fallback_distance_m=distance, require_facing=False
    )["contract_success"]


def _arrival(record, task, mesh):
    f = record["flight"]
    reached = []
    success = False
    for turn in record["turns"]:
        pose = f["poses"][turn["start"]]
        if _can_stop(task, mesh, pose, f["floor_y_m"]):
            reached.append(turn)
            if turn["code"] == 0:
                success = True
    _check(success == f["metrics"]["success"], f"Re-scored STOP mismatch for {record['id']}")
    first = reached[0] if reached else None
    return Arrival(
        success,
        f["termination"],
        first["stop_prob"] if first else None,
        bool(first and first["code"] == 0),
        len(reached),
        first["start"] if first else None,
    )


def _stats(items):
    arrived = [a for a in items if a.first_prob is not None]
    probs = [a.first_prob for a in arrived]
    missed = [a for a in arrived if not a.success]
    return {
        "ever_stoppable": len(arrived),
        "stoppable_by_s": {str(s): sum(a.reached_by(s) for a in items) for s in HORIZONS},
        "successes": len(arrived) - len(missed),
        "missed_stop": len(missed),
        "never_stoppable": len(items) - len(arrived),
        "missed_by_termination": dict(Counter(a.end for a in missed)),
        "stopped_at_first": sum(a.first_stop for a in arrived),
        "stoppable_decisions": sum(a.opportunities for a in arrived),
        "first_stop_prob": {
            "n": len(probs),
            "mean": _r(np.mean(probs)) if probs else None,
            "p50": _r(np.median(probs)) if probs else None,
            "p90": _r(np.quantile(probs, 0.90)) if probs else None,
        },
    }


def _check_replay(expected, actual):
    for key in ("case_id", "scene", "termination"):
        _check(expected[key] == actual[key], f"Replayed {key} mismatch")
    for key in ("poses", "path_length_m", "floor_y_m", "elapsed_s"):
        np.testing.assert_allclose(actual[key], expected[key], atol=3e-4, rtol=0, err_msg=key)
    for x, y in zip(expected["commands"], actual["commands"], strict=True):
        _check(x["collision_tick"] == y["collision_tick"], "First contact mismatch")
        if x["collision_tick"] is not None:
            np.testing.assert_allclose(
                x["collision_tick_fraction"], y["collision_tick_fraction"], atol=1e-5
            )
        for key in ("issued_action3", "realized_delta3"):
            np.testing.assert_allclose(x[key], y[key], atol=1e-5, rtol=0, err_msg=key)
    _check(expected["metrics"]["success"] == actual["metrics"]["success"], "Success changed")
    old, new = expected["metrics"]["semantic"], actual["metrics"]["semantic"]
    _check(old["target_mode"] == new["target_mode"], "Replayed target mode mismatch")
    if new["target_mode"] in ("object", "near"):
        for name in ("agent_center_to_target_footprint_distance_m", "robot_footprint_distance_m"):
            np.testing.assert_allclose(new[name], old[name], atol=3e-4, rtol=0, err_msg=name)
        key = "agent_center_to_target_footprint_distance_m"
        _check((old[key] <= 1.25) == (new[key] <= 1.25), "Replayed center test mismatch")
    for k in ("spl", "reference_distance_m", "final_distance_m"):
        np.testing.assert_allclose(expected["metrics"][k], actual["metrics"][k], atol=3e-4, rtol=0)


def _replay(row, record, world):
    """Use the logged digits alone. Recompute sensor, guard, 4 Hz commands and dynamics."""
    from aer_pear.env import FlightEnv
    from aer_pear.protocol import action

    class WithoutCamera(FlightEnv):
        def render(self):
            return None

    config = record["config"]
    env = WithoutCamera(row, world, turns=config["limit"], guard=config["guard"])
    env.open()
    for turn in record["turns"]:
        _check(turn["start"] == len(env.commands), "Incorrect decision boundary")
        env.step(action(turn["code"]))
    _check_replay(record["flight"], env.log())
    env.close()


def _rescore(tasks, ids, paths, metadata, nav, replay):
    from awm.habitat_extensions.benchmark import prepare_episode

    if replay:
        from aer_pear.env import World

        world = World(nav, device="cpu")
    official = load_benchmark(nav / "refs/ScaleNav")["assets"]
    labels, doors = {}, {}
    runs = {name: {} for name in paths}
    hashes = {name: hashlib.sha256() for name in paths}
    for i, key in enumerate(sorted(ids, key=lambda k: k + ".json"), 1):
        row = tasks[key]
        scene = row["scene_id"]
        if scene not in labels:
            if scene in official:
                path = nav / f"data/interior/labels/{scene}.json"
                expected = official[scene]["labels.json"]
            else:
                path = nav / f"refs/labels/{scene}.json"
                expected = {"sha256": LABELS[scene]}
            verify_file(path, expected)
            labels[scene] = path
        task = prepare_episode(prepare_task(row, labels[scene]), "habitatgs_ln")
        if task["target_mode"] == "doorway" and scene not in doors:
            path = nav / f"data/interior/navmeshes/{scene}.navmesh"
            verify_file(path, official[scene]["navmesh"])
            doors[scene] = NavMesh(path)
        for name, folder in paths.items():
            raw = (Path(folder) / f"{key}.json").read_bytes()
            hashes[name].update(hashlib.sha256(raw).digest())
            record = json.loads(raw)
            runs[name][key] = _arrival(record, task, doors.get(scene))
            if replay:
                try:
                    _replay(row, record, world)
                except (AssertionError, ValueError) as e:
                    raise ValueError(f"Replay failed: {name} {key}: {e}") from e
        if replay and (i % 50 == 0 or i == len(ids)):
            print(f"Replayed {i}/{len(ids)} tasks for {len(paths)} policies", flush=True)
    # _load validates logs without retaining all trajectories. Bind this second
    # pass to exactly the bytes it validated, even if a run was being replaced.
    for name, h in hashes.items():
        _check(h.hexdigest() == metadata[name]["logs_sha256"], f"Run changed: {name}")
    return runs


def build_arrival(tasks_path, paths, *, nav=Path("/nav"), replay=False):
    _check(paths, "Expected at least one run")
    raw = Path(tasks_path).read_bytes()
    tasks, digest = _tasks(json.loads(raw)), _hash(raw)
    metadata, images = {}, {}
    ids = None
    for name, folder in paths.items():
        results, metadata[name] = _load(folder, tasks, digest, images)
        if ids is None:
            ids = set(results)
        _check(ids == results.keys(), f"{name}: ID set mismatch")
    runs = _rescore(tasks, ids, paths, metadata, nav, replay)

    def summarize(panel):
        chosen = sorted(ids & panel)
        matched = _compare(
            {
                k: np.array([[run[i].reached_by(s) for s in HORIZONS] for i in chosen], dtype=float)
                for k, run in runs.items()
            },
            tuple(f"stoppable_{s}s_rate" for s in HORIZONS),
            [tasks[i]["scene_id"] for i in chosen],
            20000,
            231,
        )
        return {
            "delta": matched.get("delta", {}),
            "n": len(chosen),
            "total": len(panel),
            "complete": len(chosen) == len(panel),
            "ids_sha256": _hash("\n".join(chosen).encode()),
            "scores": {k: _stats([run[i] for i in chosen]) for k, run in runs.items()},
        }

    splits = {}
    for split in PANELS:
        group = {key for key, row in tasks.items() if row["split"] == split}
        if group & ids:
            strict = {k for k in group if tasks[k]["strict"] and not tasks[k]["straight"]}
            splits[split] = summarize(group)
            splits[split]["slices"] = {"strict_not_straight": summarize(strict)}
    return {
        "scope": "offline hypothetical STOP at turns[].start only",
        "physics_replayed": len(ids) * len(paths) if replay else 0,
        "primary": next(iter(paths)),
        "bootstrap": {
            "method": "paired_room_percentile",
            "draws": 20000,
            "seed": 231,
            "confidence": 0.95,
        },
        "tasks_sha256": digest,
        "runs": metadata,
        "splits": splits,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--runs", nargs="+", required=True, metavar="NAME=DIR")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--replay",
        action="store_true",
        help="Re-run all motion codes with the CPU dynamics; do not render or re-infer.",
    )
    a = p.parse_args(argv)
    paths = {}
    for token in a.runs:
        name, _, path = token.partition("=")
        if not name or not path or name in paths:
            p.error("Expected unique NAME=DIR")
        paths[name] = Path(path).resolve()
    out = a.out.resolve()
    if out == a.tasks.resolve() or any(out.is_relative_to(path) for path in paths.values()):
        p.error("Choose an output outside the input files and run directories")
    summary = build_arrival(a.tasks, paths, replay=a.replay)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for split, group in summary["splits"].items():
        for part, data in {"all": group, **group["slices"]}.items():
            print(split, part, data["n"], "of", data["total"])
            for name, stats in data["scores"].items():
                print(name, json.dumps(stats))


if __name__ == "__main__":
    main()
