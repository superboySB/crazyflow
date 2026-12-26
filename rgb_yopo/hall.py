"""Compare uncalibrated, site-calibrated and depth policies in the same reconstructed hall."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from . import evaluate, flight, model
from .suite import ROOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ply", type=Path, default=Path("data/rgb_yopo/robot_hall.ply"))
    p.add_argument("--calibrated", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    settings = evaluate.arguments(
        [
            "--ply",
            str(args.ply),
            "--bounds",
            "-6",
            "-6",
            "-0.5",
            "25",
            "6.5",
            "6.5",
            "--start",
            "-5",
            "0",
            "1.6",
            "--goal",
            "8",
            "0",
            "1.6",
            "--out",
            str(args.out),
        ]
    )
    _, _, boxes, scene, _ = evaluate.imported(settings)
    rows = []
    steps = {mode: flight.make_step(3, "splat", mode) for mode in ("rgb", "depth")}
    for tag, path, mode in (
        ("full", ROOT / "model/policy.npz", "rgb"),
        ("calibrated", args.calibrated, "rgb"),
        ("depth", ROOT / "model/expert.npz", "depth"),
    ):
        params = model.load(path, ("plan", mode))
        checksum = evaluate.digest(path)
        for y, z in itertools.product((-1, 0, 1), (1.15, 1.6, 2.05)):
            start = np.array([[-5, y, z]], "f")
            goal = np.array([[8, -y, 1.6]], "f")
            trace = next(flight.rollout(steps[mode], params, start, goal, boxes, scene, 15, 0.9))
            rows.append(
                dict(
                    tag=tag,
                    start_y=y,
                    start_z=z,
                    goal_y=-y,
                    **evaluate.metrics(trace),
                    sha256=checksum,
                )
            )
        print(tag, "arrivals", sum(r["result"] == "success" for r in rows[-9:]), "/ 9")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
