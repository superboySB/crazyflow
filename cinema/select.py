"""Run the tracking development panel, disjoint from the final benchmark."""

import argparse
from pathlib import Path

from . import evaluate, scenes

CANDIDATES = (
    "hard61",
    "track32",
    "track37",
    "frame37",
    "fast37",
    "rush32",
    "rush37",
    "rushcam",
    "rushfocus",
)
DEV = (("random", 4, 1), ("climb", 5, 1.5), ("random", 6, 1.5), ("stop", 4, 1.5), ("eight", 5, 1.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=Path("assets/models"))
    ap.add_argument("--out", type=Path, default=Path("outputs/development.csv"))
    args = ap.parse_args()
    rows = []
    for path, speed, stress in DEV:
        s = scenes.batch(
            "track",
            19984,
            48,
            30,
            count=20,
            stress=stress,
            path=path,
            speed=speed,
            loops=args.models / "loops.npz",
        )
        for m in CANDIDATES:
            weights = args.models / m / "actor.npz"
            st = evaluate.summary(evaluate.simulate(s, "track", 19984, 0, weights))
            rows.append(dict(model=m, path=path, speed=speed, stress=stress, **st))
            print(
                path,
                speed,
                stress,
                m,
                *[
                    round(st[k], 4)
                    for k in ["complete", "passed", "fov_lost_pct", "position_rmse", "frame_deg"]
                ],
                flush=True,
            )
    evaluate.write_csv(args.out, rows)
    for model in CANDIDATES:
        group = [r for r in rows if r["model"] == model]
        # Percentage of all planned frames both pre-contact and visible.
        visible = sum(r["valid"] * (1 - r["missed_pct"] / 100) for r in group)
        print(
            model,
            sum(r["complete"] for r in group),
            round(100 * visible / sum(r["planned"] for r in group), 4),
        )


if __name__ == "__main__":
    main()
