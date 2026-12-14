"""Check map/weight provenance. Compute paired success differences by held-out map."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import fmean, median


def flight(root: Path, name: str, first: int, count: int) -> dict:
    """Verify episode completeness and recover paired success counts from raw flights."""
    raw = json.loads((root / name / "report.json").read_text())
    rows, weights = raw["rows"], raw["weights"]
    if [row["seed"] for row in rows] != list(range(first, first + count)):
        raise ValueError(f"{name}: missing or reordered map seeds")
    if len({r["map_sha256"] for r in rows}) != count:
        raise ValueError(f"{name}: duplicate maps")
    for row in rows:
        if len({row[n]["initial_sha256"] for n in weights}) != 1:
            raise ValueError("initial observations differ")
    for n in weights:
        counts = []
        for metric in ("center", "sphere"):
            observed = Counter(r[n][metric] for r in rows)
            if observed != Counter(raw["summary"][n][metric]):
                raise ValueError(f"{name} {n}: stale summary")
            counts.append(observed["success"])
        print(f"{name:10} {n:16} center/sphere {counts[0]:2d} / {counts[1]:2d} of {count}")
    return raw


def check_fit(root: Path, name: str, report: dict, seeds: list[int]) -> dict[str, str]:
    """Match the exported checkpoints to the ones flown in the simulator."""
    fit = json.loads((root / name / "report.json").read_text())
    runs = fit["runs"]
    if fit["config"]["seeds"] != seeds:
        raise ValueError(f"{name}: unexpected training seeds")
    trained = {r["name"]: r["checkpoint"] for r in runs}
    used = {k: v for k, v in report["weights"].items() if k not in ("policy", "epoch50")}
    if trained != used or len(trained) != len(runs):
        raise ValueError(f"{name}: training and flight weights differ")
    for run_id, expected in trained.items():
        path = root / name / f"{run_id}.pth"
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed local checkpoint {path}")
    for mode in fit["config"]["modes"]:
        final = [r["history"][-1] for r in runs if r["name"].startswith(mode + "-")]
        if any(r["step"] != fit["config"]["steps"] for r in final):
            raise ValueError(f"{name}: unfinished run")
        if name == "long":
            print(mode, {k: round(fmean(row[k] for row in final), 6) for k in final[0]})
    return trained


def compare(rows: list[dict], names: list[str], reference: list[str], metric: str) -> None:
    """Pair by training seed first. Resample maps, keeping all seeds together."""
    if len(names) != len(reference):
        raise ValueError("mismatched training seeds")
    diffs, times = [], []
    for row in rows:
        paired = []
        for a, b in zip(names, reference):
            sa, sb = row[a][metric] == "success", row[b][metric] == "success"
            paired.append(int(sa) - int(sb))
            if sa and sb:
                times.append(row[a]["seconds"] - row[b]["seconds"])
        diffs.append(paired)
    by_map = [fmean(x) for x in diffs]
    gen = Random(20261214)
    boot = sorted(fmean(gen.choices(by_map, k=len(rows))) for _ in range(20000))
    counts = Counter(x for xs in diffs for x in xs)
    print(
        f"  {metric}: {counts[1]} wins {counts[-1]} losses, "
        f"{100 * fmean(by_map):+.2f} pp [{100 * boot[500]:+.2f},{100 * boot[19499]:+.2f}], "
        f"n_common={len(times)}, median paired seconds={round(median(times), 3) if times else None}"
    )


def main() -> None:
    """Audit the released run folders or a local reproduction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results"))
    root = parser.parse_args().root
    demos = flight(root, "demos", 10001, 144)
    dev = flight(root, "short-dev", 10129, 16)
    check_fit(root, "short-probe", dev, [31])
    for x, y in zip(demos["rows"][-16:], dev["rows"]):
        if (
            x["map_sha256"] != y["map_sha256"]
            or x["epoch50"]["initial_sha256"] != y["policy"]["initial_sha256"]
        ):
            raise ValueError("dev split differs from teacher trajectories")
    test = flight(root, "test", 11001, 80)
    if any(r["maze"] != 1 for r in (demos, dev, test)):
        raise ValueError("unexpected maze")
    if {r["map_sha256"] for r in demos["rows"]} & {r["map_sha256"] for r in test["rows"]}:
        raise ValueError("test map leakage")
    if (
        test["weights"]["policy"] != dev["weights"]["policy"]
        or test["weights"]["epoch50"] != demos["weights"]["epoch50"]
    ):
        raise ValueError("original models changed")
    trained = check_fit(root, "long", test, [31, 47, 59])
    groups = {
        "bc": [f"bc-0-{s}" for s in (31, 47, 59)],
        **{m: [f"{m}-0.1-{s}" for s in (31, 47, 59)] for m in ("jepa", "hybrid", "noact")},
    }
    if set(trained) != {n for names in groups.values() for n in names}:
        raise ValueError("incomplete long comparison")
    summarize(test, groups)
    forest = flight(root, "forest", 12001, 40)
    if forest["maze"] != 5 or forest["weights"] != test["weights"]:
        raise ValueError("expected a transfer test of the same weights on forests")
    summarize(forest, groups)


def summarize(test: dict, groups: dict[str, list[str]]) -> None:
    """Print paired comparisons for one kind of terrain."""
    for mode, names in groups.items():
        print(
            mode,
            {
                metric: sum(row[n][metric] == "success" for row in test["rows"] for n in names)
                for metric in ("center", "sphere")
            },
        )
    groups = {**groups, "policy": ["policy"] * len(groups["bc"])}
    for method, baseline in (
        ("bc", "policy"),
        ("hybrid", "policy"),
        ("jepa", "bc"),
        ("hybrid", "bc"),
        ("hybrid", "jepa"),
        ("hybrid", "noact"),
    ):
        print(f"{method} minus {baseline}")
        for metric in ("center", "sphere"):
            compare(test["rows"], groups[method], groups[baseline], metric)


if __name__ == "__main__":
    main()
