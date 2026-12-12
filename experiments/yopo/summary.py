"""Aggregate by checkpoint, then average equal-size samples across adaptation seeds."""

import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean


def compare(rows: list[dict], seeds: list[int]) -> dict:
    """Resample whole scenes with all policies together, conditional on fixed trained weights."""
    scenes = []
    for row in rows:
        pairs = [(row["results"][f"task-{seed}"], row["results"][f"jepa-{seed}"]) for seed in seeds]
        differences = {
            "sphere_pp": 100
            * mean(int(b["sphere"] == "success") - int(a["sphere"] == "success") for a, b in pairs),
            "clearance_m": mean(b["min_clearance_m"] - a["min_clearance_m"] for a, b in pairs),
            "stop_s": mean(b["seconds"] - a["seconds"] for a, b in pairs),
        }
        common = [
            b["seconds"] - a["seconds"] for a, b in pairs if a["sphere"] == b["sphere"] == "success"
        ]
        scenes.append((differences, common))
    rng = Random(7281)
    report = {}
    # Compute each paired difference on the same resampled scenes, retaining training seeds.
    n = len(scenes)
    resamples = [rng.choices(range(n), k=n) for _ in range(20_000)]
    for metric in scenes[0][0]:
        values = [d[metric] for d, _ in scenes]
        interval = None
        if len(set(values)) > 1:
            boot = sorted(sum(values[i] for i in draw) / n for draw in resamples)
            interval = [boot[499], boot[19499]]
        report[metric] = dict(
            jepa_minus_task=mean(values),
            map_percentile_95=interval,
            maps_positive=sum(v > 0 for v in values),
            maps_negative=sum(v < 0 for v in values),
        )
    times = [t for _, common in scenes for t in common]
    report["both_success"] = dict(
        pairs=len(times), jepa_minus_task_s=mean(times) if times else None
    )
    return report


def summarise(root: Path) -> dict:
    """Report source, paired variants and discordant decisions separately at each severity."""
    config = json.loads((root / "config.json").read_text())
    seeds = config["seeds"]
    probes = json.loads((root / "probe.json").read_text())
    heldout = json.loads((root / "heldout.json").read_text())
    records = {}
    for path in sorted(root.glob("flight-*.json")):
        flight = json.loads(path.read_text())
        drop = f"{flight['drop']:g}"
        rows = flight["rows"]
        if len(rows) != flight["episodes"] or len({r["seed"] for r in rows}) != len(rows):
            raise ValueError(f"{path} not complete or duplicate maps")
        condition = f"{drop}-seed-{flight['seed']}"
        if condition in records:
            raise ValueError(f"duplicate report for condition {drop}")
        if any(len({v["initial_sha256"] for v in r["results"].values()}) != 1 for r in rows):
            raise ValueError(f"unpaired starts in {path}")
        scores = {}
        for name, reading in probes.items():
            trials = [r["results"][name] for r in rows]
            scores[name] = dict(
                **reading[drop],
                offline_cost=heldout[name][drop]["trajectory"],
                offline_score=heldout[name][drop]["score"],
                episodes=len(trials),
                center_success=sum(t["center"] == "success" for t in trials),
                envelope_success=sum(t["sphere"] == "success" for t in trials),
                min_clearance_m=mean(t["min_clearance_m"] for t in trials),
                time_to_stop_s=mean(t["seconds"] for t in trials),
            )
        # Use paired task outcomes, preserving the same scene and adaptation seed in each pair.
        changed = {}
        for seed in seeds:
            outcomes = [
                tuple(r["results"][f"{m}-{seed}"]["sphere"] == "success" for m in ("task", "jepa"))
                for r in rows
            ]
            changed[seed] = dict(
                wins=outcomes.count((False, True)), losses=outcomes.count((True, False))
            )
        averages = {}
        for method in ("task", "jepa"):
            averages[method] = {
                k: mean(scores[f"{method}-{s}"][k] for s in seeds) for k in scores["source"]
            }
        records[condition] = dict(
            per_model=scores,
            method_means=averages,
            jepa_vs_task=changed,
            paired=compare(rows, seeds),
        )
    if not records:
        raise FileNotFoundError(f"No flight reports in {root}")
    return records


def main() -> None:
    """Print summary JSON for the supplied directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(summarise(parser.parse_args().folder), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
