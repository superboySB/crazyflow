"""Check exported weights, training evidence and optional per-episode replay files."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(name):
    return hashlib.sha256((Path("assets/policies") / f"{name}.npz").read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, help="output directory from ./gap compare")
    parser.add_argument("--strict", action="store_true", help="require exact archived metrics")
    args = parser.parse_args()
    if args.strict and not args.episodes:
        parser.error("--strict requires --episodes")
    docs = Path("docs/results")
    training = json.loads((docs / "training.json").read_text())
    report = json.loads((docs / "summary.json").read_text())
    assert len(training) == 20
    assert set(training) == {p.stem for p in Path("assets/policies").glob("*.npz")}
    for name, info in training.items():
        assert sha(name) == info["sha256"]
        cfg, last = info["config"], info["curve"][-1]
        assert info["step"] in {x["step"] for x in info["curve"]}
        assert last["step"] == cfg["steps"]
        assert last["samples"] == cfg["steps"] * 32 * cfg["batch"]
    assert len(report) == len({(r["name"], r["suite"]) for r in report}) == 94
    if args.episodes:
        replay = json.loads((args.episodes / "summary.json").read_text())
        by_key = {(r["name"], r["suite"]): r for r in replay}
        assert len(replay) == len(by_key) == len(report)
    rolls = None
    for row in report:
        assert row["seed"] == 714203 and row["batch"] == 512 and row["episodes"] == 8192
        assert row["nonfinite"] == 0
        assert row["success_rate"] == row["success"] / row["episodes"]
        name, suite = row["name"], row["suite"]
        if name not in {"pd", "observer"}:
            assert sha(name) == row["sha256"]
        if args.episodes:
            fresh = by_key[name, suite]
            for key in ("seed", "batch", "episodes", "height", "domain", "blind", "sha256", "kind"):
                assert fresh[key] == row[key], (name, suite, key)
            if args.strict:
                assert fresh == row, (name, suite)
            elif fresh["success"] != row["success"]:
                print(
                    f"{name} / {suite} change in successes: {fresh['success'] - row['success']:+d}"
                )
            row = fresh
            assert row["nonfinite"] == 0
            assert row["success_rate"] == row["success"] / row["episodes"]
            with np.load(args.episodes / f"{name}-{suite}.npz", allow_pickle=False) as raw:
                valid = raw["valid"] & ~raw["grounded"] & raw["passed"] & ~raw["collision"]
                np.testing.assert_array_equal(valid, raw["success"])
                assert len(valid) == row["episodes"] and valid.sum() == row["success"]
                assert raw["collision"].sum() == row["collision"]
                if rolls is None:
                    rolls = raw["roll"].copy()
                np.testing.assert_array_equal(rolls, raw["roll"])
                cross = np.isfinite(raw["margin"])
                assert cross.sum() == row["reached"]
                if cross.any():
                    np.testing.assert_allclose(raw["short_mm"][cross].mean(), row["short_mae_mm"])
                    np.testing.assert_allclose(
                        np.percentile(raw["margin"][cross], 5) * 1000, row["margin_p05_mm"]
                    )
    for name in ("focus", "aug", "rgb"):
        camera = json.loads((docs / f"camera-{name}.json").read_text())
        assert camera["sha256"] == sha(name)
        a, b = (set(camera[k]["successful_indices"]) for k in ("analytic", "mujoco"))
        assert len(a) == camera["analytic"]["success"]
        assert len(b) == camera["mujoco"]["success"]
        assert len(a & b) == camera["paired"]["both"]
        assert len(a - b) == camera["paired"]["analytic_only"]
        assert len(b - a) == camera["paired"]["mujoco_only"]
    print(f"Verified {len(training)} policy hashes, {len(report)} test rows and 3 camera checks.")
    if args.episodes:
        print(f"Rechecked {sum(row['episodes'] for row in report):,} episode outcomes.")


if __name__ == "__main__":
    main()
