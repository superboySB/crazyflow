"""Run every seed's checkpoint on the same independent 100 Hz benchmark."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import numpy as np

from . import plant
from .cases import VIDEOS, plan
from .evaluate import fly, inputs, metrics, read
from .suite import labels, load_run


def run(base, out, workers=1):
    # The full batch keeps the same XLA vectorization as the primary comparison.
    # Small changes in rounding can decide borderline failures.
    cases = [case for case, _ in VIDEOS] + list(plan())
    take = [
        i
        for i, case in enumerate(cases)
        if i == 0 or (case.hz == 100 and case.group in ("mixed", "stress", "route", "grid"))
    ]
    s = inputs(cases)
    p, c = plant.load()

    def measure(label):
        config, best, _ = load_run(base, label)
        model = read(base / label / "best.npz")
        d = jax.device_get(fly(p, c, s, model, False))
        row = dict(
            run=label,
            seed=config["seed"],
            envs=config["envs"],
            updates=config["steps"],
            transitions=config["envs"] * config["steps"] * config["horizon"],
            step=best["step"],
            score=best["score"],
        )
        data = [(cases[i], metrics(d, i)) for i in take]
        for group in ("demo", "stress", "mixed", "route", "grid"):
            cut = [v for case, v in data if case.group == group]
            row[group + "_cm"] = float(np.mean([v["penalty_cm"] for v in cut]))
            row[group + "_completed"] = sum(v["complete"] for v in cut)
        print(label, round(row["demo_cm"], 3), round(row["mixed_cm"], 3), flush=True)
        return row

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(measure, labels()))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--runs", type=Path, default=Path("release/runs"))
    arg.add_argument("--out", type=Path, default=Path("outputs/replicates.csv"))
    arg.add_argument("--workers", type=int, default=1)
    a = arg.parse_args()
    run(a.runs, a.out, a.workers)
