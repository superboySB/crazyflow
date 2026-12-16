"""Audit paired saved rollouts. Optional episode_reach.jsonl supplies semantic STOP opportunities."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def records(path, family):
    rows = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            mode, seed = row["policy"].rsplit("-", 1)
            if mode != family:
                continue
            key = row["scene"], row["episode"], int(seed)
            if key in rows:
                raise ValueError(f"Duplicate {key} in {path}")
            rows[key] = row
    return rows


def load(folder, family):
    rows = records(folder / "episode_results.jsonl", family)
    path = folder / "episode_reach.jsonl"
    reach = records(path, family) if path.exists() else None
    tasks = {k[:2] for k in rows}
    if (
        len(tasks) != 157
        or len({k[0] for k in tasks}) != 45
        or rows.keys() != {(*task, seed) for task in tasks for seed in range(3)}
    ):
        raise ValueError(f"Expected 157 tasks in 45 scenes for three seeds of {family}")
    if reach is not None and reach.keys() != rows.keys():
        raise ValueError("Incomplete STOP audit")
    for key, row in rows.items():
        reason, commands, metrics = row["termination"], row["commands"], row["metrics"]
        stopped = reason == "model_stop"
        if (
            reason not in ("model_stop", "collision", "max_steps")
            or row["steps"] != len(commands)
            or len(row["stop_probabilities"]) != len(commands) + int(stopped)
            or metrics["success"] != (stopped and metrics["semantic"]["contract_success"])
        ):
            raise ValueError(f"Invalid termination or success for {key}")
        row["outcome"] = ("success" if metrics["success"] else "false_stop") if stopped else reason
        row["changes"] = [
            max(abs(x - y) for x, y in zip(c["model_action3"], c["base"], strict=True)) > 1e-6
            for c in commands
        ]
        if reach is not None:
            audit = reach[key]
            if (
                audit["steps"] != len(commands)
                or audit["termination"] != reason
                or audit["actual_success"] != metrics["success"]
                or audit["last_decision_step"] != len(commands) - int(not stopped)
                or (metrics["success"] and not audit["decision_only_success"])
            ):
                raise ValueError(f"Inconsistent STOP audit for {key}")
            row["reach"] = audit
    return rows


def recurrence(keys):
    tasks = Counter(k[:2] for k in keys)
    return {
        "trials": sum(tasks.values()),
        "tasks": len(tasks),
        "scenes": len({k[0] for k in tasks}),
        "seed_counts": Counter(tasks.values()),
    }


def proximity(row):
    front, right, rear, left = row["commands"][-1]["tof_min_m"]
    # Fixed reporting boundary inherited from summarize_waypoint.py. No control logic.
    if front <= 0.5:
        return "front"
    if min(right, left) <= 0.5:
        return "side"
    return "rear" if rear <= 0.5 else "none"


def describe(rows):
    def counts(kind, group):
        report = recurrence(group)
        data = [rows[k] for k in group]
        report["actions_changed"] = sum(sum(x["changes"]) for x in data)
        report["trials_changed"] = sum(any(x["changes"]) for x in data)
        report["median_steps"] = median(x["steps"] for x in data)
        if kind in ("success", "false_stop"):
            report["within_reference_1.25m"] = sum(
                x["metrics"]["final_distance_m"] <= 1.25 for x in data
            )
            report["median_reference_m"] = median(x["metrics"]["final_distance_m"] for x in data)
            report["median_region_error_m"] = median(
                x["metrics"]["semantic"]["navigation_error"] for x in data
            )
            report["penultimate_waypoint_within_0.65m"] = sum(
                bool(x["commands"]) and sum(z * z for z in x["commands"][-1]["waypoint"]) <= 0.65**2
                for x in data
            )
        if "reach" in data[0]:
            hits = [x["reach"] for x in data if x["reach"]["decision_only_success"]]
            report["entered"] = len(hits)
            if hits:
                report["median_decisions_after_entry"] = median(
                    h["last_decision_step"] - h["decision_only_first_step"] for h in hits
                )
            if kind == "collision":
                last = [x for x in data if x["reach"]["last_legal_success"]]
                report["inside_before_collision"] = len(last)
                report["last_positive_inside"] = sum(
                    x["stop_probabilities"][-1] >= 0.5 for x in last
                )
        return report

    report = {
        "by_seed": {
            seed: Counter(r["outcome"] for k, r in rows.items() if k[-1] == seed)
            for seed in range(3)
        },
        "outcomes": {
            kind: counts(kind, [k for k, r in rows.items() if r["outcome"] == kind])
            for kind in sorted({x["outcome"] for x in rows.values()})
        },
        "failures": recurrence(k for k, x in rows.items() if not x["metrics"]["success"]),
        "total_actions": sum(x["steps"] for x in rows.values()),
        "target_modes": Counter(
            x["metrics"]["semantic"]["target_mode"] for k, x in rows.items() if k[2] == 0
        ),
    }
    if "reach" in next(iter(rows.values())):
        report["start_hits"] = sum(x["reach"]["start_success"] for x in rows.values())
        report["never_entered"] = recurrence(
            k for k, x in rows.items() if not x["reach"]["decision_only_success"]
        )
    collisions = [x for x in rows.values() if x["outcome"] == "collision"]
    if collisions and "tof_min_m" in collisions[0]["commands"][-1]:
        bins = {}
        for kind in ("front", "side", "rear", "none"):
            group = [x for x in collisions if proximity(x) == kind]
            bins[kind] = {
                "collisions": len(group),
                "also_near_previous": sum(
                    len(x["commands"]) >= 2 and min(x["commands"][-2]["tof_min_m"]) <= 0.5
                    for x in group
                ),
                "ever_changed": sum(any(x["changes"]) for x in group),
                "final_changed": sum(x["changes"][-1] for x in group),
            }
        report["pre_collision_tof"] = bins
    return report


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError("Unpaired task keys")
    matrix = {}
    for k, x in a.items():
        y = b[k]
        if (
            any(x[f] != y[f] for f in ("instruction", "seed", "mode", "stabilized_virtual_camera"))
            or x["poses"][0] != y["poses"][0]
        ):
            raise ValueError(f"Inconsistent task conditions for {k}")
        matrix.setdefault(f"{x['outcome']} -> {y['outcome']}", []).append(k)
    result = {}
    for name, group in sorted(matrix.items()):
        entry = recurrence(group)
        entry["candidate_changed"] = sum(any(b[k]["changes"]) for k in group)
        if "reach" in b[group[0]]:
            entry["candidate_entered"] = sum(b[k]["reach"]["decision_only_success"] for k in group)
        result[name] = entry
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval", type=Path, default=Path("runs/waypoint/eval"))
    p.add_argument("--baseline", type=Path, help="Defaults to the same evaluation directory")
    p.add_argument("--baseline-policy", default="wp")
    p.add_argument("--candidate", default="wp-net")
    args = p.parse_args()
    a = load(args.baseline or args.eval, args.baseline_policy)
    b = load(args.eval, args.candidate)
    print(
        json.dumps(
            {"baseline": describe(a), "candidate": describe(b), "pairs": compare(a, b)},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
