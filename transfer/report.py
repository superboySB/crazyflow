"""Audit per-policy evidence and paired differences across training seeds and scenes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def paired(delta: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Resample training seeds and map IDs (or balloon trials) independently."""
    rng = np.random.default_rng(20261214)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.stack([np.bincount(inverse, weights=row) for row in delta])
    draws = []
    for _ in range(20):
        seeds = rng.integers(len(delta), size=(500, len(delta)))
        ids = rng.integers(len(counts), size=(500, len(counts)))
        by_group = sums[seeds].mean(axis=1)
        sample = np.take_along_axis(by_group, ids, axis=1).sum(axis=1) / counts[ids].sum(axis=1)
        draws.extend(sample)
    return 100 * np.percentile(draws, (2.5, 97.5))


def analyze(path: Path, recheck: bool, strict: bool = False) -> None:
    """Verify a stage and compare strategies under paired training and scene draws."""
    task = path.name
    balloon = task == "balloon"
    data = dict(np.load(path / "episodes.npz"))
    if recheck:
        replay = dict(np.load(Path("/results") / path.parent.name / task / "recheck.npz"))
        for k, value in data.items():
            if k in ("map_ids", "seed", "seeds", "map_seed"):
                np.testing.assert_array_equal(replay[k], value)
            elif not k.endswith(("_return", "_time")):
                if replay[k].shape != value.shape:
                    raise ValueError(f"Episode count mismatch for {k}")
                changes = np.count_nonzero(replay[k] != value)
                print(path.parent.name, task, k, "outcomes changed", changes, "/", value.size)
                if strict:
                    np.testing.assert_array_equal(replay[k], value)
        data = replay
    groups = data["map_ids"]
    info = {}
    for file in sorted(path.glob("[0-9]*-*.json")):
        row = json.loads(file.read_text())
        key = file.stem
        if row["task"] != task or key != f"{row['seed']}-{row['arm']}":
            raise ValueError(f"Incorrect metadata in {file}")
        model = file.with_suffix(".npz")
        if hashlib.sha256(model.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Weight checksum mismatch: {key}")
        if "encoder_source_sha256" in row:
            source_stage = {"readout": "confirm", "refit": "replica"}[path.parent.name]
            source = path.parents[1] / source_stage / task / model.name
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["encoder_source_sha256"]:
                raise ValueError(f"Source mismatch: {source}")
            with np.load(source) as orig, np.load(model) as refit:
                for field in (k for k in orig if k.startswith("enc_")):
                    np.testing.assert_array_equal(orig[field], refit[field])
        if (
            data[key].shape != groups.shape
            or not np.isin(data[key], range(7 if balloon else 5)).all()
        ):
            raise ValueError(f"Invalid episode evidence: {key}")
        info.setdefault(row["arm"], {})[row["seed"]] = row
    if not info:
        raise ValueError(f"No trained policies found under {path}")
    seeds = list(info["bc"])
    print(path.parent.name, task, "seeds", seeds, "worlds", len(groups))

    def success(codes: np.ndarray) -> np.ndarray:
        return (codes == 1) | ((codes == 2) & balloon)

    print("teacher", success(data["teacher"]).sum())
    results = {}
    for arm, runs in info.items():
        if list(runs) != seeds:
            raise ValueError(f"Unpaired seeds for {arm}")
        keys = [f"{s}-{arm}" for s in seeds]
        hits = np.array([success(data[k]) for k in keys], int)
        results[arm] = hits
        r2 = np.mean([row["r2"] for row in runs.values()], axis=0)
        probe = [r2[:3].mean(), *(r2[3:] if not balloon else [r2[3:].mean()])]
        mse = np.mean([row["mse"] for row in runs.values()])
        count = hits.sum()
        print(
            f"{arm:8} {count}/{hits.size} {100 * hits.mean():.2f}% {hits.sum(1).tolist()}"
            f" MSE {mse:.6f} R² {np.round(probe, 4)}"
        )
    comparisons = [("local", "bc"), ("hybrid", "bc"), ("hybrid", "local")]
    if "fwd" in results and "inv" not in results:
        comparisons += [
            ("fwd", "bc"),
            ("noinv", "bc"),
            ("noinv", "fwd"),
            ("local", "fwd"),
            ("hybrid", "noinv"),
            ("hybrid", "fwd"),
        ]
    if "inv" in results:
        comparisons += [(k, "bc") for k in ("inv", "fwd", "tan")]
        comparisons += [
            ("hybrid", "noinv"),
            ("hybrid", "nofwd"),
            ("local", "inv"),
            ("local", "fwd"),
            ("nofwd", "inv"),
            ("noinv", "fwd"),
            ("nofwd", "tan"),
            ("noinv", "tan"),
            ("hybrid", "fwd"),
        ]
    if "inv" in results:
        # Change one factor at a time under every setting of the other two.
        effects = {
            "I": [("inv", "bc"), ("local", "fwd"), ("nofwd", "tan"), ("hybrid", "noinv")],
            "F": [("fwd", "bc"), ("local", "inv"), ("noinv", "tan"), ("hybrid", "nofwd")],
            "T": [("tan", "bc"), ("nofwd", "inv"), ("noinv", "fwd"), ("hybrid", "local")],
        }
        for factor, pairs in effects.items():
            delta = np.mean([results[a] - results[b] for a, b in pairs], axis=0)
            print(
                f"Mean {factor} effect {100 * delta.mean():+.2f} pp"
                f" CI {paired(delta, groups).round(2)}"
            )
    for arm, ref in comparisons:
        if arm not in results or ref not in results:
            continue
        delta = results[arm] - results[ref]
        pos, neg = (delta > 0).sum(), (delta < 0).sum()
        ci = "" if len(seeds) == 1 else f" CI {paired(delta, groups).round(2)}"
        print(f"{arm}-{ref} {100 * delta.mean():+.2f} pp ({pos} gains, {neg} losses){ci}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("/code/evidence"))
    parser.add_argument(
        "--recheck", action="store_true", help="Compare recheck.npz with saved outcomes"
    )
    parser.add_argument(
        "--strict", action="store_true", help="Require identical outcome codes on replay"
    )
    args = parser.parse_args()
    records = sorted(args.root.rglob("episodes.npz"))
    if not records:
        parser.error("No episode records found")
    for path in records:
        analyze(path.parent, args.recheck or args.strict, args.strict)
