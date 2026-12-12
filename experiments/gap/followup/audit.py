"""Rebuild summaries from the per-scene success flags without running JAX or training."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

RUNS = {
    "pilot": "pilot",
    "confirm": "main",
    "controls": "main",
    "longer": "main",
    "robust": "robust",
    "fresh": "fresh",
    "fresh-controls": "fresh",
}


def interval(delta):
    """Resample paired training seeds and common scenes independently with replacement."""
    n, m = delta.shape
    # Collapse identical sign patterns over the seeds. Multinomial samples
    # of patterns give the exact distribution of sampling the scenes.
    patterns, count = np.unique(delta.T, axis=0, return_counts=True)
    rng = np.random.default_rng(702111)
    draws = []
    for _ in range(20):
        seeds = rng.multinomial(n, np.full(n, 1.0 / n), size=1000)
        scenes = rng.multinomial(m, count / m, size=1000)
        draws.extend(np.sum((scenes @ patterns) * seeds, axis=1) * (100.0 / (m * n)))
    return np.quantile(draws, [0.025, 0.975])


def collect(root):
    flags = defaultdict(dict)
    results = defaultdict(list)
    for folder, group in RUNS.items():
        location = root / folder
        args = json.loads((location / "config.json").read_text())
        rows = json.loads((location / "results.json").read_text())
        raw = np.load(location / "episodes.npz", allow_pickle=False)
        modes = args.get("modes") or [f"weight{weight:g}" for weight in args["weights"]]
        expected = {(seed, mode) for seed in args["seeds"] for mode in modes}
        if group == "robust":
            expected.add((args["seeds"][0], "hold"))
            expected = {
                (protocol, *e) for e in expected for protocol in ("iid", "periodic", "clean")
            }
        for r in rows:
            mode = r["mode"] if "mode" in r else f"weight{r['weight']:g}"
            seed = r["seed"]
            label = f"seed{seed}-{mode}"
            bucket = group
            if group == "robust":
                bucket = r["protocol"]
                label = f"{bucket}-{label}"
                expected.remove((bucket, seed, mode))
                assert r["expert3"] == r["n"]
            else:
                expected.remove((seed, mode))
            ok = raw[label]
            assert ok.dtype == np.bool_ and len(ok) == r["n"] == 128 * args["eval_batches"]
            assert ok.sum() == r["success"] and r["valid"] == r["n"]
            key = (bucket, mode)
            assert seed not in flags[key]
            flags[key][seed] = ok
            results[key].append(r)
            if "wins" in r:
                ref = raw[f"seed{seed}-weight0"]
                assert r["wins"] == (ok & ~ref).sum() and r["losses"] == (~ok & ref).sum()
            if "wins_vs_jepa" in r:
                ref = flags[bucket, "weight10"][seed]
                assert (
                    r["wins_vs_jepa"] == (ok & ~ref).sum()
                    and r["losses_vs_jepa"] == (~ok & ref).sum()
                )
        assert not expected
        raw.close()
    return flags, results


def compare(flags, bucket, treatment, control):
    arm = flags[bucket, treatment]
    ref = flags[bucket, control]
    assert set(arm) == set(ref)
    delta = np.stack([arm[s].astype(int) - ref[s] for s in sorted(arm)])
    bounds = interval(delta)
    return dict(
        group=bucket,
        arm=treatment,
        control=control,
        paired_delta_pp=100 * delta.mean(),
        sd_pp=100 * delta.mean(1).std(ddof=1),
        ci_lower_pp=bounds[0],
        ci_upper_pp=bounds[1],
        seeds_better=int((delta.sum(1) > 0).sum()),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def write_csv(output, rows):
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with output.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    flags, results = collect(args.root)
    summaries, pairs = [], []
    for (bucket, mode), rows in results.items():
        total = sum(r["n"] for r in rows)
        success = sum(r["success"] for r in rows)
        row = dict(
            group=bucket,
            mode=mode,
            seeds=len(rows),
            success=success,
            n=total,
            success_pct=100 * success / total,
        )
        for k in ("median_mm", "rmse_mm", "r2", "hidden_mse", "action_mse"):
            if k in rows[0]:
                row[k] = np.mean([r[k] for r in rows])
        summaries.append(row)
        if mode not in ("weight10", "hold") and bucket not in ("clean", "pilot"):
            pairs.append(compare(flags, bucket, "weight10", mode))
        if bucket == "clean":
            for f in flags[bucket, mode].values():
                np.testing.assert_array_equal(next(iter(flags[bucket, "hold"].values())), f)
    pairs.extend([compare(flags, "main", "bc4hidden", m) for m in ("bc4", "bc4image")])
    pairs.extend([compare(flags, "fresh", m, "image1") for m in ("combined1", "combined10")])
    write_csv(args.output / "summary.csv", summaries)
    write_csv(args.output / "paired.csv", pairs)
    print(
        "checked",
        sum(len(rows) for rows in results.values()),
        "models/protocols,",
        sum(r["n"] for r in summaries),
        "flights",
    )


if __name__ == "__main__":
    main()
