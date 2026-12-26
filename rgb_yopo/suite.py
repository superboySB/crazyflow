"""Paired evaluation with held-out scene seeds, frozen per-model protocols and speed sweeps."""

import argparse
import csv
from pathlib import Path

from . import evaluate

ROOT = Path("assets/rgb_yopo")
# tag -> (path relative to assets/rgb_yopo, mode, renderer, speed in m/s)
CASES = {
    "full": ("model/policy.npz", "rgb", "ray", 3),
    "splat": ("model/policy.npz", "rgb", "splat", 3),
    "slow": ("model/policy.npz", "rgb", "ray", 2),
    "fast": ("model/policy.npz", "rgb", "ray", 4),
    "depth": ("model/expert.npz", "depth", "ray", 3),
    "before": ("model/distilled.npz", "rgb", "ray", 3),
    "baseline": ("baseline/policy.npz", "single", "ray", 3),
    "single": ("single/policy.npz", "single", "ray", 3),
    "temporal": ("temporal/policy.npz", "rgb", "ray", 3),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--seed", type=int, default=7300)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--save", type=int, nargs="*", default=[0, 1])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for tag in args.cases:
        file, mode, camera, speed = CASES[tag]
        print(tag, file)
        config = evaluate.arguments(
            [
                "--out",
                str(args.out / tag),
                "--mode",
                mode,
                "--camera",
                camera,
                "--model",
                str(args.root / file),
                "--speed",
                str(speed),
                "--episodes",
                str(args.episodes),
                "--seed",
                str(args.seed),
                "--save",
                *map(str, args.save),
            ]
        )
        rows.extend(dict(tag=tag, **r) for r in evaluate.run(config))
    with (args.out / "episodes.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
