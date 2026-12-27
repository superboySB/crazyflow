"""One row per scheduled trial. Never drop a restart, timeout or missing episode."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse(folder):
    meta = json.loads((folder / "attempts.json").read_text())
    steps = meta["steps"]
    if not steps or meta["limit"] != 64 or len(steps) > 64 or min(steps) < 0:
        raise ValueError(folder)
    metrics = folder / "episode_metrics.csv"
    if not metrics.is_file():
        if len(steps) != meta["limit"]:
            raise RuntimeError(f"Incomplete run {folder}")
        return dict(
            status="exhausted",
            success=0,
            first=0,
            attempts=len(steps),
            resets_at_zero=steps.count(0),
            steps=sum(steps),
            seconds="",
            return_sum="",
            pre_rmse_mm="",
            post_norm_mm="",
        )
    with metrics.open() as f:
        (row,) = csv.DictReader(f)
    files = sorted(folder.glob("attempt-*.npz"))
    lengths = []
    for trace in files:
        with np.load(trace, allow_pickle=False) as traj:
            lengths.append(len(traj["time"]))
            errors = np.linalg.norm(traj["action"][:, :3] - traj["position"], axis=-1)
    if lengths != [s for s in steps if s] or not steps[-1]:
        raise ValueError(f"Inconsistent trajectories for {folder}")
    success = int(row["success"] == "True")
    status = "ok" if success else "crash" if row["crashed"] == "True" else "failed"
    return dict(
        status=status,
        success=success,
        first=int(success and len(steps) == 1),
        attempts=len(steps),
        resets_at_zero=steps.count(0),
        steps=sum(steps),
        seconds=float(row["episode_duration"]),
        return_sum=float(row["episode_return"]),
        pre_rmse_mm=float(row["avg_position_rmse"]) * 1000,
        post_norm_mm=1000 * float(errors.mean()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/pairs.csv"))
    args = parser.parse_args()
    records = []
    for variant, seeds in (("EADP", [7291, 7409, 8191]), ("DP", [7291, 3407, 4903])):
        for seed in seeds:
            for task in ("peg", "cabinet", "valve"):
                if variant == "DP" and seed != 7291 and task != "peg":
                    continue
                methods = ["official", "learned", "fixed"]
                for observer in methods:
                    prefix = "pure-" if variant == "DP" else ""
                    name = f"{prefix}{observer}-{task}-{seed}"
                    result = parse(args.root / name)
                    records.append(
                        dict(policy=variant, seed=seed, task=task, controller=observer, **result)
                    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for variant in ("EADP", "DP"):
        for method in ("official", "learned", "fixed"):
            rows = [r for r in records if r["policy"] == variant and r["controller"] == method]
            print(
                variant,
                method,
                len(rows),
                "scheduled",
                sum(r["success"] for r in rows),
                "successful",
                sum(r["first"] for r in rows),
                "on first attempt",
                sum(r["attempts"] for r in rows),
                "attempts",
            )


if __name__ == "__main__":
    main()
