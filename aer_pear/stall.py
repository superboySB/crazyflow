"""Validate an optional early STOP using only prefixes of unmodified, greedy flights.

A rule can end a flight at an existing decision. It cannot move it or undo STOP.
Only the scoring pass uses the goal. No new forward pass or visual observation is
required, and no action may be added after a timeout or a collision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from aer_pear.control import should_stop
from aer_pear.loops import validation
from aer_pear.report import _check, _compare, _hash, _load, _tasks
from scale_nav.geometry import realized

GRID = [(0, 0)] + [(cm, prob) for cm in (10, 30, 60, 125) for prob in (0.3, 0.1, 0.01, 0)]


def first_override(record, rule):
    poses = np.array(record["flight"]["poses"])
    turns = record["turns"]
    for prev, current in pairwise(turns):
        if current["code"] == 0:
            break
        t = current["start"]
        f, r, _ = realized(poses[prev["start"]], poses[t])
        state = {
            "flight": {"move": prev["code"]},
            "odometry": {"forward_cm": round(100 * f), "right_cm": round(100 * r)},
        }
        if should_stop(state, current["stop_prob"], *rule):
            return t
    return None


def _score(world, row, record, rules):
    from aer_pear.arrival import _can_stop

    # Fix the interventions before giving the scorer access to the task.
    indices = [first_override(record, rule) for rule in rules]
    flight = record["flight"]
    answers = {None: int(flight["metrics"]["success"])}
    if any(t is not None for t in indices):
        task = world.task(row)
        mesh, _ = world.geometry(row["scene_id"])
        for t in set(indices) - {None}:
            answers[t] = int(_can_stop(task, mesh, flight["poses"][t], flight["floor_y_m"]))
    return [[answers[t], int(t is not None)] for t in indices]


def _effect(a, raw):
    diff = a[:, 0] - raw[:, 0]
    return {
        "successes": int(a[:, 0].sum()),
        "interventions": int(a[:, 1].sum()),
        "gained": int((diff > 0).sum()),
        "lost": int((diff < 0).sum()),
    }


def analyze(tasks_path, paths, frozen=None):
    from aer_pear.env import World

    raw = tasks_path.read_bytes()
    tasks = _tasks(json.loads(raw))
    digest = _hash(raw)
    panels = ("novel", "test") if frozen else ("val",)
    if frozen:
        _check(frozen["tasks_sha256"] == digest and "validation" in frozen, "Bad selection")
        ids = sorted(
            (k for k, row in tasks.items() if row["split"] in panels), key=lambda k: k + ".json"
        )
    else:
        ids = sorted(
            (r["id"] for r in validation(list(tasks.values()), 96)), key=lambda k: k + ".json"
        )
        _check(len(ids) == 96, "Need all validation tasks")
    out = {"tasks_sha256": digest, "runs": {}, "chosen": {}}
    images, scores = {}, {}
    world = World()
    for name, folder in paths.items():
        results, meta = _load(folder, tasks, digest, images)
        _check(set(ids) == results.keys(), "Wrong flight set for " + name)
        config = meta["config"]
        _check(
            config["ablation"] == "none"
            and config["guard"]
            and not config.get("stop_bias")
            and not config.get("stop_cm")
            and meta["checkpoint_sha256"],
            "Expected a trained, unmodified policy",
        )
        out["runs"][name] = meta
        rules = GRID
        if frozen:
            _check(
                meta["checkpoint_sha256"] == frozen["runs"][name]["checkpoint_sha256"],
                "Model changed",
            )
            rule = tuple(frozen["chosen"][name])
            _check(rule in GRID, "Unknown rule")
            rules = [GRID[0], rule]
        checksums = hashlib.sha256()
        rows = []
        for k in ids:
            raw = (folder / (k + ".json")).read_bytes()
            checksums.update(hashlib.sha256(raw).digest())
            rows.append(_score(world, tasks[k], json.loads(raw), rules))
        _check(checksums.hexdigest() == meta["logs_sha256"], "Log changed during scoring")
        a = np.array(rows)
        scores[name] = a
        if not frozen:
            grid = [dict(rule=r, **_effect(a[:, i], a[:, 0])) for i, r in enumerate(rules)]
            out.setdefault("validation", {})[name] = grid
            # Tie order: disabled, smallest displacement, largest confidence threshold.
            rule = max(grid, key=lambda x: x["successes"])["rule"]
        out["chosen"][name] = rule
    if frozen:
        out["splits"] = {}
        for panel in panels:
            use = [i for i, k in enumerate(ids) if tasks[k]["split"] == panel]
            rooms = [tasks[ids[i]]["scene_id"] for i in use]
            data = {n: a[use, 1, :1] for n, a in scores.items()}
            stats = _compare(data, ("success_rate",), rooms, 20000, 231)
            stats["effect"] = {n: _effect(a[use, 1], a[use, 0]) for n, a in scores.items()}
            out["splits"][panel] = stats
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", type=Path, default=Path("/nav/runs/tasks.json"))
    p.add_argument("--pear", type=Path, required=True)
    p.add_argument("--bc", type=Path, required=True)
    p.add_argument(
        "--frozen", type=Path, help="Apply a previous validation selection to novel and test"
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    paths = {"pear": a.pear, "bc": a.bc}
    frozen = json.loads(a.frozen.read_bytes()) if a.frozen else None
    if (
        (a.frozen and not frozen)
        or a.out.resolve() in [v.resolve() for v in (a.tasks, a.frozen) if v]
        or any(a.out.resolve().is_relative_to(v.resolve()) for v in paths.values())
    ):
        p.error("Check selection and output paths")
    result = analyze(a.tasks, paths, frozen)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["chosen"], result.get("splits", ""))


if __name__ == "__main__":
    main()
