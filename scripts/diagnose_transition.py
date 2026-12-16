"""Read-only audit of adjacent executed waypoints and semantic STOP opportunities."""

import argparse
import itertools
import json
from collections import Counter
from math import cos, dist, hypot, sin
from pathlib import Path
from statistics import median

from scripts.diagnose_waypoint import compare, load, recurrence


def residual(old, motion, new):
    """Magnitude and signed range correction in meters, clockwise-positive yaw."""
    f, r, yaw = motion
    x, y = old[0] - f, old[1] - r
    c, s = cos(yaw), sin(yaw)
    prior = (c * x + s * y, c * y - s * x)
    return dist(new, prior), hypot(*new) - hypot(*prior)


def summarize(rows):
    lengths = []
    shifts = []
    net = []
    start = []
    entered = []
    post_entry = []
    for row in rows.values():
        commands = row["commands"]
        if commands:
            start.append(hypot(*commands[0]["waypoint"]))
        pairs = [
            residual(a["waypoint"], a["realized_delta3"], b["waypoint"])
            for a, b in itertools.pairwise(commands)
        ]
        if pairs:
            lengths.append(median(d for d, _ in pairs))
            shifts.append(median(s for _, s in pairs))
            net.append(sum(s for _, s in pairs))
        i = row["reach"]["decision_only_first_step"]
        if i is not None and i < len(commands):
            entered.append(hypot(*commands[i]["waypoint"]))
            if pairs[i:]:
                post_entry.append(sum(s for _, s in pairs[i:]))
    return {
        "outcomes": Counter(r["outcome"] for r in rows.values()),
        "adjacent_trials": len(lengths),
        "start_range": median(start) if start else None,
        "median_jump": median(lengths) if lengths else None,
        "median_radial": median(shifts) if shifts else None,
        "net_radial": median(net) if net else None,
        "post_entry_n": len(post_entry),
        "post_entry_sum": median(post_entry) if post_entry else None,
        "entry_range_n": len(entered),
        "entry_range": median(entered) if entered else None,
    }


def lost(a, b):
    compare(a, b)
    keys = [k for k in b if a[k]["outcome"] == "success" and b[k]["outcome"] != "success"]
    groups = {}
    subsets = {}
    for outcome in ("false_stop", "collision", "max_steps"):
        group = [k for k in keys if b[k]["outcome"] == outcome]
        hit = [b[k] for k in group if b[k]["reach"]["decision_only_success"]]
        unseen = [k for k in group if not b[k]["reach"]["decision_only_success"]]
        delay = [
            r["reach"]["last_decision_step"] - r["reach"]["decision_only_first_step"] for r in hit
        ]
        groups[outcome] = {
            "trials": len(group),
            "entered": len(hit),
            "last_legal_inside": sum(r["reach"]["last_legal_success"] for r in hit),
            "median_after_entry": median(delay) if delay else None,
            "never_shorter": sum(
                b[k]["steps"] < a[k]["steps"] and b[k]["path_length_m"] < a[k]["path_length_m"]
                for k in unseen
            ),
            "never_longer": sum(
                b[k]["steps"] > a[k]["steps"] and b[k]["path_length_m"] > a[k]["path_length_m"]
                for k in unseen
            ),
        }
        if outcome == "false_stop":
            subsets["short_stop"] = {
                k: b[k]
                for k in unseen
                if b[k]["steps"] < a[k]["steps"] and b[k]["path_length_m"] < a[k]["path_length_m"]
            }
            subsets["passed_stop"] = {
                k: b[k] for k in group if b[k]["reach"]["decision_only_success"]
            }
        elif outcome == "collision":
            subsets["entered_collision"] = {
                k: b[k] for k in group if b[k]["reach"]["decision_only_success"]
            }
            subsets["unseen_collision"] = {k: b[k] for k in unseen}
    for label, subset in subsets.items():
        if subset:
            subsets[label] = dict(
                start_hits=sum(r["reach"]["start_success"] for r in subset.values()),
                shorter_initial_range=sum(
                    hypot(*r["commands"][0]["waypoint"]) < hypot(*a[k]["commands"][0]["waypoint"])
                    for k, r in subset.items()
                ),
                baseline_start_range=median(
                    hypot(*a[k]["commands"][0]["waypoint"]) for k in subset
                ),
                median_steps=median(r["steps"] for r in subset.values()),
                **summarize(subset),
            )
    return {
        "subsets": subsets,
        "losses": recurrence(keys),
        "gains": sum(a[k]["outcome"] != "success" and b[k]["outcome"] == "success" for k in b),
        "groups": groups,
        "paired": {
            label: summarize({k: rows[k] for k in keys}) for label, rows in (("from", a), ("to", b))
        }
        if keys
        else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    data = {}
    for name in ("waypoint", "original", "legacy", "transition", "control"):
        folder = (args.runs if name == "waypoint" else args.runs / "vla") / name / "eval"
        data[name] = load(folder, "wp-net")
        print(name, json.dumps(summarize(data[name])))
    for first, second in (
        ("legacy", "transition"),
        ("waypoint", "original"),
        ("control", "transition"),
    ):
        print(first, second, json.dumps(lost(data[first], data[second])))


if __name__ == "__main__":
    main()
