"""Paired map/seed bootstrap for the BC and JEPA primary contrast, in percentage points."""

import argparse
from pathlib import Path

import numpy as np
from report import write_csv


def compare(data, group, name, seeds, draws=20000, arm="jepa", control="bc"):
    rng = np.random.default_rng(1745)
    maps = data[("replica" if group in ("replica", "sun-check") else "main") + "/maps"]
    ids, weight = np.unique(maps, return_counts=True)
    changes = []
    for seed in seeds:
        prefix = f"{group}/{name}-{seed}-"
        treated = data[prefix + arm + "/outcome"] == 1
        ref = "replica" if group == "sun-check" and control == "bc" else group
        base = data[f"{ref}/{name}-{seed}-{control}/outcome"] == 1
        delta = treated.astype(float) - base
        changes.append([delta[maps == m].sum() for m in ids])
    # Draw two independent sets of cluster multiplicities. The very same maps
    # are retained across training seeds, and both arms always travel together.
    table = np.asarray(changes)
    a = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=draws)
    b = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=draws)
    rates = 100.0 * ((a @ table) * b).sum(1) / (len(seeds) * (b @ weight))
    low, high = np.quantile(rates, [0.025, 0.975])
    return dict(
        group=group,
        arm=arm,
        control=control,
        teacher=name,
        seeds=" ".join(map(str, seeds)),
        maps=len(ids),
        delta_pp=float(100 * table.sum() / len(seeds) / len(maps)),
        low_pp=low,
        high_pp=high,
        positive_maps=int((table.sum(0) > 0).sum()),
        positive_seeds=int((table.sum(1) > 0).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    first = list(range(21, 27))
    fresh = list(range(31, 37))
    with np.load(args.directory / "episodes.npz") as data:
        rows = [
            compare(data, group, teacher, first)
            for group in ("confirm", "small")
            for teacher in ("ppo", "appo")
        ]
        rows.extend(
            compare(data, "replica", "ppo", seeds) for seeds in (first, fresh, first + fresh)
        )
        for arm, control in [("intact", "bc"), ("sadl", "bc"), ("sadl", "intact")]:
            rows.append(compare(data, "sun-check", "ppo", fresh, arm=arm, control=control))
    write_csv(args.directory / "paired.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
