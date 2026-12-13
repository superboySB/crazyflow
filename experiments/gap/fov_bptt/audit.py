"""Check pairing and summarize every flight, resampling experiment seeds and test scenes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(before: np.ndarray, after: np.ndarray) -> dict:
    """Draw one scene histogram per replicate, shared by all resampled training seeds."""
    y = after.astype(int) - before.astype(int)
    m, n = y.shape
    patterns, freq = np.unique(y.T, axis=0, return_counts=True)
    rng = np.random.default_rng(65492)
    s_counts = rng.multinomial(m, np.full(m, 1 / m), size=20000)
    x_counts = rng.multinomial(n, freq / n, size=20000)
    estimate = (x_counts * (s_counts @ patterns.T)).sum(1) * 100 / (m * n)
    return {
        "gained": (y > 0).sum(1).tolist(),
        "lost": (y < 0).sum(1).tolist(),
        "delta_pp": float(y.mean() * 100),
        "per_seed_pp": (y.mean(1) * 100).tolist(),
        "paired_bootstrap_95_pp": np.percentile(estimate, [2.5, 97.5]).tolist(),
    }


def finite_median(x: np.ndarray) -> float | None:
    """Return the median clearance among flights reaching the wall slab."""
    use = x[np.isfinite(x)]
    return float(np.median(use)) if len(use) else None


def results(folder: Path) -> dict:
    """Recompute paired comparisons and check the common initial minibatch in each trial."""
    settings = json.loads((folder / "settings.json").read_text())
    probe = json.loads((folder / "probe.json").read_text())
    seeds = settings["seeds"]
    arms = settings["arms"]
    n = settings["eval_batches"] * 128
    assert (
        settings["source_sha256"]
        == hashlib.sha256(Path("assets/comparison.npz").read_bytes()).hexdigest()
    )
    keys = [
        set(range(start, start + count))
        for start, count in [
            (settings["eval_seed"], settings["eval_batches"]),
            (settings["eval_seed"] + 1000, 4),
            (probe["seed"], 8),
        ]
    ]
    assert sum(map(len, keys)) == len(set.union(*keys))
    curves = {}
    for seed in seeds:
        firsts = []
        for arm in arms:
            tag = f"{seed}-{arm}"
            logs = [json.loads(line) for line in (folder / f"{tag}.jsonl").read_text().splitlines()]
            assert [row["step"] for row in logs] == list(
                range(settings["chunk"], settings["steps"] + 1, settings["chunk"])
            )
            assert np.isfinite([row["mean"] for row in logs]).all()
            firsts.append(logs[0]["first"][:5])
            curves[tag] = {row["step"]: row["development"] for row in logs if "development" in row}
        np.testing.assert_allclose(firsts, np.broadcast_to(firsts[0], (len(arms), 5)), atol=2e-6)
    answer = {"seeds": seeds, "episodes_per_seed": n, "development": curves}
    for view in ["roi", "wide"]:
        table = {}
        observations = {}
        for arm in ["initial", *arms]:
            tags = ["initial"] if arm == "initial" else [f"{seed}-{arm}" for seed in seeds]
            records = []
            for tag in tags:
                with np.load(folder / f"{tag}-{view}.npz") as z:
                    records.append(dict(z))
            passed = np.stack([row["success"] for row in records])
            assert passed.shape == (len(tags), n) and passed.dtype == np.bool_
            observations[arm] = passed
            table[arm] = {
                "success": passed.sum(1).tolist(),
                "percent": float(passed.mean() * 100),
                "median_clearance_mm": [finite_median(z["margin_mm"]) for z in records],
                "no_overlap": [int(np.isinf(z["margin_mm"]).sum()) for z in records],
                "flights_with_removed_signal": [int(z["clipped"].sum()) for z in records],
            }
            if arm != "initial":
                table[arm]["vs_initial"] = compare(observations["initial"], passed)
                if arm != "bptt":
                    table[arm]["vs_bptt"] = compare(observations["bptt"], passed)
        answer[view] = table
    averages = {}
    for arm in arms:
        values = [probe["policies"][f"{s}-{arm}"] for s in seeds]
        averages[arm] = {key: float(np.mean([row[key] for row in values])) for key in values[0]}
    answer["probe_mean"] = averages
    return answer


def main() -> None:
    """Print statistics as portable JSON."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(json.dumps(results(args.folder), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
