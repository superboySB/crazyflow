"""Validate paired balloon trials and compare isolated prediction and spread terms."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

SEEDS = (45, 46, 47)
ARMS = {
    "base": ("confirm", "base"),
    "spread": ("components", "spread"),
    "prediction": ("components", "prediction"),
    "both": ("strong-a", "jepa"),
}


def episodes(path: Path, refit: bool) -> dict[str, dict]:
    """Validate the episode keys and declared success counts in a single table."""
    if refit:
        path = path / "readout"
    report = json.loads((path / "summary.json").read_text())
    assert report["eval_seeds"] == [6905, 6906]
    if refit:
        assert [report["fit_seed"], report["test_seed"]] == [6907, 6908]
    else:
        assert report["probe_seeds"] == [6907, 6908] and report["batch"] == 256
    rows = {}
    with (path / "episodes.csv").open() as f:
        for row in csv.DictReader(f):
            name = row["name" if refit else "policy"]
            case = (int(row["seed" if refit else "eval_seed"]), int(row["episode"]))
            outcome = rows.setdefault(name, {})
            assert case not in outcome
            outcome[case] = row["outcome"] in ("hit", "too_fast_contact")
    cases = {(seed, i) for seed in (6905, 6906) for i in range(256)}
    assert rows.keys() == report["policies"].keys()
    for name, outcomes in rows.items():
        assert outcomes.keys() == cases
        metrics = report["policies"][name]
        assert metrics["n"] == len(cases) and metrics["hits"] == sum(outcomes.values())
        metrics["passed"] = {key for key, flag in outcomes.items() if flag}
    return report["policies"]


def summarize(root: Path, refit: bool) -> list[dict]:
    """Compute paired differences per training seed, keeping repeated scenes paired."""
    runs = {folder: episodes(root / folder, refit) for folder, _ in set(ARMS.values())}
    base = runs["confirm"]
    rows = []
    for arm, (directory, suffix) in ARMS.items():
        trial = [runs[directory][f"{s}-{suffix}"] for s in SEEDS]
        controls = [base[f"{s}-base"] for s in SEEDS]
        wins = [len(x["passed"] - b["passed"]) for x, b in zip(trial, controls, strict=True)]
        losses = [len(b["passed"] - x["passed"]) for x, b in zip(trial, controls, strict=True)]
        paired = [100 * (w - lost) / 512 for w, lost in zip(wins, losses, strict=True)]
        hits = [x["hits"] for x in trial]
        rows.append(
            dict(
                arm=arm,
                hits_by_seed=hits,
                wins_by_seed=wins,
                losses_by_seed=losses,
                hits=sum(hits),
                n=512 * len(SEEDS),
                success_pct=100 * mean(hits) / 512,
                delta_pp=mean(paired),
                sample_sd_pp=stdev(paired),
                **{
                    metric: mean(x[metric] for x in trial)
                    for metric in (
                        ("action_mse",) if refit else ("excitation", "position_r2", "velocity_r2")
                    )
                },
            )
        )
    return rows


def main() -> None:
    """Read the published statistics or another directory with the same layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    output = {
        "training_seeds": SEEDS,
        "original": summarize(args.results, False),
        "refit": summarize(args.results, True),
    }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
