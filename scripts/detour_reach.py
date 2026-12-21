"""Measure STOP opportunities at the 4 Hz policy decisions of matched detours."""

import argparse
import json
from functools import cache
from pathlib import Path

from scripts.summarize_detours import (
    CASES,
    MODELS,
    REPORT,
    VISIBILITY,
    check,
    decode,
    digest,
    identities,
    read,
)

PUBLISHED = REPORT.with_name("detours-reach.json")


def collect(folders, report, root):
    from awm.habitat_extensions.benchmark import prepare_episode

    from scale_nav.data import load_benchmark, prepare_task, verify_file
    from scale_nav.navmesh import NavMesh
    from scripts.fly_detours import scenario
    from scripts.image_goal_reach import opportunities, stop_here

    benchmark = load_benchmark(root / "refs/ScaleNav")
    targets = {(t["scene_id"], t["episode_id"]): t for t in benchmark["episodes"]}
    cases = read(CASES)
    ids = {c["id"]: i for i, c in enumerate(cases)}
    data = root / "data/interior"

    @cache
    def contract(i):
        c = cases[i]
        s = c["scene"]
        t = scenario(targets[s, c["episode"]], c)
        labels = data / "labels" / (s + ".json")
        verify_file(labels, benchmark["assets"][s]["labels.json"])
        task = prepare_episode(prepare_task(t, labels), "habitatgs_ln")
        mesh = None
        if task["target_mode"] == "doorway":
            nav = data / "navmeshes" / (s + ".navmesh")
            verify_file(nav, benchmark["assets"][s]["navmesh"])
            mesh = NavMesh(nav)
        return task, mesh

    def opportunity(r, task, mesh):
        def hit(k):
            return stop_here(r["poses"][k], r["floor_y_m"], task, mesh)

        stops = opportunities(r["steps"], r["termination"], hit)
        check(not stops["start_success"], "Start already in goal")
        check(
            r["metrics"]["success"]
            == (r["termination"] == "model_stop" and stops["last_legal_success"]),
            "Wrong final score",
        )
        return stops["decision_only_no_start_first_step"]

    first = {name: [None] * (len(cases) * 3) for name in MODELS}
    seen = set()
    for folder in folders:
        for file in sorted(folder.glob("*__*.json")):
            r = read(file)
            if r["binding"]["direct"]:
                continue
            i = ids[r["episode"]]
            (name, seed), start, v = decode(r, cases[i], report["assets"])
            j = 3 * i + seed
            check(
                (name, j) not in seen
                and start == report["starts"][i]
                and v == report["runs"][name][j],
                "Mismatched flight",
            )
            task, mesh = contract(i)
            check(task["instruction"] == r["instruction"], "Wrong instruction")
            first[name][j] = opportunity(r, task, mesh)
            seen.add((name, j))
    check(len(seen) == len(cases) * 3 * len(MODELS), "Missing guarded flights")
    return first


def statistics(first, report):
    result = {}
    visible = [r["visible"] for r in read(VISIBILITY) for _ in range(3)]
    check(set(first) == set(MODELS), "Missing models")
    for name, steps in first.items():
        outcomes = [r[0] for r in report["runs"][name]]
        check(len(steps) == len(visible) == len(outcomes), "Wrong flight count")
        for k, c in zip(steps, outcomes, strict=True):
            check(k is not None or c != "S", "Success without legal STOP")
            check(k is None or type(k) is int and 1 <= k <= 100, "Invalid first stop")
        for key, mask in (("all", [True] * len(steps)), ("visible", visible)):
            failures = [
                step for step, c, ok in zip(steps, outcomes, mask, strict=True) if ok and c != "S"
            ]
            missed = sum(x is not None for x in failures)
            result.setdefault(key, {})[name] = {
                "failed": len(failures),
                "passed_goal": missed,
                "never_in_goal_at_decision": len(failures) - missed,
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", nargs="?", const=PUBLISHED, type=Path)
    mode.add_argument("--flights", type=Path, nargs="+")
    p.add_argument("--report", type=Path, default=REPORT)
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--output", type=Path, default=Path("/nav/runs/detours/reach.json"))
    a = p.parse_args()
    report = read(a.report)
    check(
        report["assets"] == identities()
        and report["statistics"]["visibility_sha256"] == digest(VISIBILITY),
        "Incompatible report",
    )
    if a.verify:
        d = read(a.verify)
        check(
            d["paired_report_sha256"] == digest(a.report)
            and d["statistics"] == statistics(d["first_step"], report),
            "Changed decisions or results",
        )
    else:
        first = collect(a.flights, report, a.nav)
        d = {
            "paired_report_sha256": digest(a.report),
            "first_step": first,
            "statistics": statistics(first, report),
        }
        a.output.parent.mkdir(exist_ok=True, parents=True)
        a.output.write_text(json.dumps(d, allow_nan=False) + "\n")
    print(json.dumps(d["statistics"], indent=2))


if __name__ == "__main__":
    main()
