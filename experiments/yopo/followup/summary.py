"""Compute paired scene-cluster summaries from raw JSON without GPU dependencies."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean


def compare(rows: list, seeds: list[int], left: str, right: str) -> dict:
    """Subtract matched scene outcomes and resample scenes, retaining all training seeds."""
    changes = {}
    by_map = []
    times = []
    for seed in seeds:
        pairs = [tuple(r["results"][f"{m}-{seed}"] for m in (left, right)) for r in rows]
        data = []
        for a, b in pairs:
            hit_a, hit_b = a["sphere"] == "success", b["sphere"] == "success"
            if hit_a and hit_b:
                times.append(b["seconds"] - a["seconds"])
            data.append([int(hit_b) - int(hit_a), b["min_clearance_m"] - a["min_clearance_m"]])
        by_map.append(data)
        changes[seed] = dict(wins=sum(v[0] > 0 for v in data), losses=sum(v[0] < 0 for v in data))
    report = dict(
        changes=changes, both_success=len(times), paired_duration_s=mean(times) if times else None
    )
    n = len(rows)
    rng = Random(809)
    draws = [rng.choices(range(n), k=n) for _ in range(20000)]
    for i, name in enumerate(("envelope_rate", "clearance_m")):
        v = [mean(s[j][i] for s in by_map) for j in range(n)]
        interval = None
        if len(set(v)) > 1:
            distribution = sorted(sum(v[j] for j in draw) / n for draw in draws)
            interval = [distribution[499], distribution[19499]]
        report[name] = dict(
            mean_delta=mean(v),
            map_bootstrap_95=interval,
            better_maps=sum(x > 0 for x in v),
            worse_maps=sum(x < 0 for x in v),
        )
    return report


def results(rows: list, keys: list[str]) -> dict:
    """Aggregate a method over all its runs and maps."""
    group = [row["results"][key] for row in rows for key in keys]
    return dict(
        trials=len(group),
        center=sum(t["center"] == "success" for t in group),
        envelope=sum(t["sphere"] == "success" for t in group),
        mean_min_clearance_m=mean(t["min_clearance_m"] for t in group),
        mean_stop_s=mean(t["seconds"] for t in group),
    )


def main() -> None:
    """Read complete, hash-verified reports for all policies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    config = json.loads((root / "config.json").read_text())
    seeds = config["seeds"]
    keys = {"source": ["source"], **{m: [f"{m}-{s}" for s in seeds] for m in config["methods"]}}
    probes = json.loads((root / "probe.json").read_text())
    grouped = {}
    for name, names in keys.items():
        grouped[name] = {
            drop: {field: mean(probes[k][drop][field] for k in names) for field in metrics}
            for drop, metrics in probes["source"].items()
        }
    records = {}
    for path in sorted(root.glob("flight-*.json")):
        f = json.loads(path.read_text())
        rows = f["rows"]
        if len(rows) != f["episodes"] or len({r["map_sha256"] for r in rows}) != len(rows):
            raise ValueError(f"Missing or duplicate maps in {path}")
        for row in rows:
            if len({t["initial_sha256"] for t in row["results"].values()}) != 1:
                raise ValueError(f"Unpaired poses in {path}")
        records[path.name] = dict(
            per_model={k: results(rows, [k]) for k in probes},
            methods={m: results(rows, names) for m, names in keys.items()},
            contrasts={
                f"{b}_minus_{a}": compare(rows, seeds, a, b)
                for a, b in (("task", "predict"), ("predict", "sadl"), ("task", "sadl"))
            },
        )
    if not records:
        raise ValueError("No flight files")
    print(json.dumps(dict(probes=grouped, flights=records), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
