"""Estimate paired changes in first-attempt lock rate, resampling whole seeds."""

import argparse
import csv
from pathlib import Path

import numpy as np

MODELS = ("base", "const", "learned", "control", "fixedfast", "high")
PAIRS = (
    ("base", "learned"),
    ("base", "control"),
    ("base", "high"),
    ("control", "high"),
    ("fixedfast", "high"),
    ("learned", "high"),
    ("const", "learned"),
)


def analyze(path):
    with path.open() as f:
        records = list(csv.DictReader(f))
    rng = np.random.default_rng(9741)
    for wind, start, count in (("0.6", 100, 24), ("1.2", 100, 24), ("1.0", 220, 8)):
        selected = [
            r
            for r in records
            if r["wind"] == wind
            and r["split"] != "tune"
            and r["guidance"] in ("proposed_rpi", "proposed")
        ]
        assert len(selected) == 2 * count * len(MODELS)
        index = {(r["model"], int(r["seed"]), r["guidance"]): r for r in selected}
        assert len(index) == len(selected)
        offsets = {}
        groups = {}
        for model in MODELS:
            rows = [
                index[model, i, g]
                for i in range(start, start + count)
                for g in ("proposed_rpi", "proposed")
            ]
            for r in rows:
                xy = r["dx"], r["dy"]
                assert offsets.setdefault(r["seed"], xy) == xy
            groups[model] = np.asarray([int(r["first"]) for r in rows]).reshape(count, 2)
        resample = rng.integers(0, count, (20000, count))
        for ref, new in PAIRS:
            d = groups[new] - groups[ref]
            boots = d[resample].mean(axis=(1, 2))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            yield dict(
                wind=wind,
                reference=ref,
                candidate=new,
                seeds=count,
                pairs=d.size,
                gained=int((d > 0).sum()),
                lost=int((d < 0).sum()),
                difference_pp=round(100 * float(d.mean()), 2),
                low_pp=round(100 * float(lo), 2),
                high_pp=round(100 * float(hi), 2),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("release/docking/landings.csv"))
    p.add_argument("--output", type=Path, default=Path("outputs/contrast.csv"))
    args = p.parse_args()
    records = list(analyze(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
