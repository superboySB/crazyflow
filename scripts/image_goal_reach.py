"""Counterfactual STOP diagnostics on saved HabitatGS-LN rollouts only.

Pose i is the observation after i commands, before command i+1. A collision
records a fractional contact pose, which is never a legal STOP opportunity.
No controller, model or renderer is run. These metrics cannot select a policy.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

import numpy as np

from scale_nav.data import load_benchmark, prepare_task, verify_file
from scale_nav.geometry import to_habitat
from scale_nav.navmesh import NavMesh
from scale_nav.rollout import score, xz
from scripts.evaluate_full import publish, save

FIELDS = (
    "actual",
    "oracle",
    "oracle_no_start",
    "decision_only",
    "decision_only_no_start",
    "any_legal",
    "any_legal_no_start",
    "last_legal",
    "last_legal_no_start",
)


def stop_here(pose, floor, task, mesh):
    """Use the exact success subroutine of rollout.score, assuming immediate STOP.

    Object tasks use the released robot/target footprint contract, so no
    geodesic or SPL computation is needed. Doorways use navmesh distance.
    """
    from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal, navigation_success

    world = np.asarray(pose, dtype=float).copy()
    world[2] += floor
    position, yaw = to_habitat(world)
    distance = None
    if task["target_mode"] == "doorway":
        goal = np.asarray(task["goal_xyz"])[[0, 2]]
        distance = mesh.distance(mesh.snap(xz(world)), goal)
        if not np.isfinite(distance):
            raise ValueError("Disconnected doorway reference")
    elif not task["target_contract"].get("semantic_target_footprint_world_xz"):
        raise ValueError("Object task lacks an official footprint")
    detail = evaluate_semantic_goal(
        position,
        yaw,
        task,
        fallback_radius_m=1.25,
        fallback_distance_m=distance,
        require_facing=False,
    )
    return bool(navigation_success(detail, stopped_via_model=True, require_model_stop=True))


def opportunities(n, reason, hit):
    """Find earliest hits without interpolating between recorded control boundaries."""
    if reason not in ("model_stop", "model_stop_after_action", "collision", "max_steps"):
        raise ValueError(f"Unexpected termination {reason}")
    if n < 0 or (n == 0 and reason != "model_stop"):
        raise ValueError("Invalid step count")
    # Only model_stop means the policy was actually queried on pose n.
    last_decision = n if reason == "model_stop" else n - 1
    # The teacher can also request a STOP on completion of the issued action.
    last_oracle = n if reason == "model_stop_after_action" else last_decision
    last_legal = n - int(reason == "collision")
    start_hit = hit(0)
    after_start = next((i for i in range(1, last_legal + 1) if hit(i)), None)
    first = 0 if start_hit else after_start
    last_hit = hit(last_legal)
    result = {
        "last_decision_step": last_decision,
        "last_legal_step": last_legal,
        "start_success": start_hit,
        "last_legal_success": last_hit,
        "last_legal_no_start_success": last_legal > 0 and last_hit,
    }
    for name, bound in (
        ("oracle", last_oracle),
        ("decision_only", last_decision),
        ("any_legal", last_legal),
    ):
        for suffix, i in (("", first), ("_no_start", after_start)):
            reached = i is not None and i <= bound
            result[name + suffix + "_success"] = reached
            result[name + suffix + "_first_step"] = i if reached else None
    return result


def diagnose(row, task, mesh):
    n, reason = row["steps"], row["termination"]
    poses = np.asarray(row["poses"], dtype=float)
    collisions = [i for i, cmd in enumerate(row["commands"]) if cmd["collision_tick"] is not None]
    if (
        len(row["commands"]) != n
        or poses.shape != (n + 1, 4)
        or not np.isfinite(poses).all()
        or abs(row["floor_y_m"] - mesh.floor_y) > 1e-5
        or collisions != ([n - 1] if reason == "collision" else [])
    ):
        raise ValueError("Invalid trajectory, collision marker, or floor")

    @cache
    def hit(i):
        return stop_here(poses[i], row["floor_y_m"], task, mesh)

    flags = opportunities(n, reason, hit)
    actual = bool(score(task, row, mesh)["success"])
    if actual != row["metrics"]["success"] or actual != (
        reason.startswith("model_") and flags["last_legal_success"]
    ):
        raise ValueError("Stored result or STOP diagnostic disagrees with rollout.score")
    return {
        "scene": row["scene"],
        "episode": row["episode"],
        "policy": row["policy"],
        "termination": reason,
        "steps": n,
        "actual_success": actual,
        **flags,
    }


def summarize(rows):
    counts = {}
    for name in FIELDS:
        count = sum(r[name + "_success"] for r in rows)
        counts[name + "_successes"] = count
        counts[name + "_sr"] = count / len(rows)
    first = [r["oracle_first_step"] for r in rows if r["oracle_success"]]
    return {
        "episodes": len(rows),
        "policies": sorted({r["policy"] for r in rows}),
        "terminations": dict(Counter(r["termination"] for r in rows)),
        "start_successes": sum(r["start_success"] for r in rows),
        "missed_stops": sum(r["oracle_success"] and not r["actual_success"] for r in rows),
        "median_first_step_when_reached": float(np.median(first)) if first else None,
        **counts,
    }


def records(path):
    if path.suffix == ".json":
        yield json.loads(path.read_bytes())
    else:
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def run(args):
    from awm.habitat_extensions.benchmark import prepare_episode

    benchmark = load_benchmark(args.source)
    targets = {(r["scene_id"], r["episode_id"]): r for r in benchmark["episodes"]}

    @cache
    def mesh_for(scene):
        path = args.data / "navmeshes" / (scene + ".navmesh")
        verify_file(path, benchmark["assets"][scene]["navmesh"])
        return NavMesh(path)

    @cache
    def labels_for(scene):
        path = args.data / "labels" / (scene + ".json")
        verify_file(path, benchmark["assets"][scene]["labels.json"])
        return path

    @cache
    def task_for(scene, episode):
        task = prepare_task(targets[scene, episode], labels_for(scene))
        return prepare_episode(task, "habitatgs_ln")

    seen = set()
    results = []
    policies, families = defaultdict(list), defaultdict(list)
    for path in args.results:
        for row in records(path):
            scene, episode, policy = row["scene"], row["episode"], row["policy"]
            key = scene, episode, policy
            if key in seen or (scene, episode) not in targets:
                raise ValueError(f"Duplicate or unknown trajectory {key}")
            if row["mode"] != "state_dynamics" or not row["stabilized_virtual_camera"]:
                raise ValueError(f"Unexpected evaluation mode for {key}")
            seen.add(key)
            result = diagnose(row, task_for(scene, episode), mesh_for(scene))
            results.append(result)
            policies[policy].append(result)
            families[re.sub(r"-[0-9]+$", "", policy)].append(result)
    if not results:
        raise ValueError("No trajectories")
    if not args.partial and any(len(rows) != len(targets) for rows in policies.values()):
        raise ValueError(
            "Incomplete benchmark coverage. Use --partial only for a diagnostic sample."
        )
    report = {
        "benchmark": benchmark["benchmark"],
        "partial": args.partial,
        "trajectories": len(results),
        "stop_opportunities": {
            "oracle": "All action decision boundaries plus an actual after-action STOP",
            "decision_only": "Only boundaries on which the policy was queried",
            "any_legal": "All completed control boundaries, including the time-limit endpoint",
            "last_legal": "Final completed boundary, just before the last action on collision",
            "no_start": "Exclude pose 0 while retaining all episodes in the denominator",
        },
        "policies": {k: summarize(v) for k, v in sorted(policies.items())},
        "families": {k: summarize(v) for k, v in sorted(families.items())},
    }
    results.sort(key=lambda r: (r["scene"], r["episode"], r["policy"]))
    args.output.mkdir(parents=True, exist_ok=True)
    publish(
        args.output / "episode_reach.jsonl",
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in results),
    )
    save(args.output / "reach_summary.json", report)
    print(f"Audited {len(results)} trajectories from {len(policies)} policies at {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="ScaleNav checkout")
    parser.add_argument("--data", required=True, type=Path, help="Verified benchmark assets")
    parser.add_argument(
        "--results",
        required=True,
        type=Path,
        nargs="+",
        help="JSONL files or single JSON records, with distinct policy/episode keys",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--partial", action="store_true", help="Allow incomplete groups for smoke checks"
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
