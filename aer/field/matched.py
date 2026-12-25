"""Compare the original and changed starts for the exact same tasks, seeds and policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aer.field.scores import _difference, _features, _intervals, _stats, summarize


def compare(root: Path) -> dict:
    """Include every paired case and retain whole rooms in paired bootstrap draws."""
    names = ("standard", "blocked")
    summaries = [summarize(root / n) for n in names]
    if summaries[0]["bindings"] != summaries[1]["bindings"]:
        raise ValueError("Changed policy or sensor across panels")
    tasks = [json.loads((root / n / "panel.json").read_bytes())["tasks"] for n in names]
    pairs = []
    for key, t in tasks[1].items():
        ref = t["scene_id"] + "-" + t["source_episode"]
        if any(
            tasks[0][ref][f] != t[f]
            for f in (
                "scene_id",
                "instruction",
                "target_mode",
                "target_label",
                "target_instance_id",
                "goal_xyz",
            )
        ):
            raise ValueError(f"Unmatched instruction or target for {key}")
        pairs.append((ref, key))
    if len(set(a for a, b in pairs)) != len(pairs):
        raise ValueError("Duplicate original")
    rooms = np.tile(np.array([tasks[0][r]["scene_id"] for r, _ in pairs]), 3)
    report = dict(tasks=len(pairs), rooms=len(set(rooms)), policies={}, comparisons={})
    records = {}
    for family in ("jepa", "bc", "tinyj", "tinyb"):
        values = []
        for mode, name in enumerate(names):
            rows = [
                json.loads((root / name / f"{p[mode]}__{family}{seed}.json").read_bytes())
                for seed in range(3)
                for p in pairs
            ]
            values.append(np.array([_features(r) for r in rows], dtype=float))
        a, b = values
        info = dict(
            standard=_stats(a),
            blocked=_stats(b),
            blocked_minus_standard=_difference(b, a),
            ci95=_intervals(b - a, rooms, 20000, True),
        )
        report["policies"][family] = info
        records[family] = values
    for j, b in [("jepa", "bc"), ("tinyj", "tinyb")]:
        left, right = records[j], records[b]
        delta = [a - bc for a, bc in zip(left, right, strict=True)]
        report["comparisons"][j + "-" + b] = dict(
            original=_difference(left[0], right[0]),
            blocked=_difference(left[1], right[1]),
            change_pp=float((delta[1] - delta[0])[:, 0].mean() * 100),
            change_ci95=_intervals(delta[1] - delta[0], rooms, 20000, True)["success_pp"],
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("/nav/runs/field"))
    a = p.parse_args()
    report = compare(a.root)
    (a.root / "release").mkdir(parents=True, exist_ok=True)
    (a.root / "release/matched.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, info in report["policies"].items():
        print(
            name,
            info["standard"]["successes"],
            info["blocked"]["successes"],
            info["ci95"]["success_pp"],
        )
