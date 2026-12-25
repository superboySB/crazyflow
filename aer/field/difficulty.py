"""Lower bound on the remaining semantic gap before the first blocked point."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import shapely as sh
from awm.habitat_extensions.benchmark import prepare_episode
from awm.habitat_extensions.semantic_goal import evaluate_semantic_goal
from scale_nav.data import load_benchmark, prepare_task, verify_file
from scale_nav.navmesh import NavMesh
from scripts.detour_cases import obstruction

from aer.field.flights import panel


def audit(nav: Path, cases: bytes) -> dict:
    """Test a straight flight toward the benchmark goal with the best possible heading.

    Relax the robot footprint to its enclosing disk. A positive lower bound is
    sufficient for failure of every stop on that segment, including any yaw.
    It does not rule out a different straight line to the same semantic object.
    """
    b = load_benchmark(nav / "refs/ScaleNav")
    tasks = panel(b, cases)["tasks"]
    gaps = {}
    for key, r in tasks.items():
        scene = r["scene_id"]
        root = nav / "data/interior"
        labels = root / "labels" / (scene + ".json")
        path = root / "navmeshes" / (scene + ".navmesh")
        verify_file(path, b["assets"][scene]["navmesh"])
        verify_file(labels, b["assets"][scene]["labels.json"])
        task = prepare_episode(prepare_task(r, labels), "habitatgs_ln")
        coords = task["target_contract"]["semantic_target_footprint_world_xz"]
        detail = evaluate_semantic_goal(
            task["start_xyz"], 0.0, task, fallback_radius_m=1.25, require_facing=False
        )
        if (
            detail["target_footprint_count"] != 1
            or detail["target_footprint_max_distance_m"] != 1.25
        ):
            raise ValueError("Expected one semantic object and a 1.25 m threshold")
        a, z = np.asarray([r["start_xyz"], r["goal_xyz"]])[:, [0, 2]]
        stats = obstruction(NavMesh(path), a, z)
        if not stats:
            raise ValueError("Unobstructed start")
        entry = a + (z - a) * stats["entry_m"] / stats["direct_m"]
        segment = sh.LineString([a, entry])
        distance = segment.distance(sh.Polygon(coords))
        disk = detail["robot_footprint_body_offset_m"] + detail["robot_footprint_body_radius_m"]
        gaps[key] = round(distance - disk - detail["target_footprint_max_distance_m"], 6)
    strict = [k for k, v in gaps.items() if v > 0.001]
    return dict(cases=hashlib.sha256(cases).hexdigest(), strict=strict, lower_bound_m=gaps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--cases", type=Path, default=Path("/nav/runs/field/cases.json"))
    p.add_argument("--out", type=Path, default=Path("/nav/runs/field/difficulty.json"))
    a = p.parse_args()
    report = audit(a.nav, a.cases.read_bytes())
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(
        len(report["strict"]),
        "of",
        len(report["lower_bound_m"]),
        "require deviation from the goal line",
    )
