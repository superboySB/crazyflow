"""Verify per-flight outcomes and aggregate paired map and training seed differences."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GROUPS = {
    "first-eval": 6,
    "pilot-eval": 8,
    "confirm-holdout": 120,
    "keep-holdout": 30,
    "aux-eval": 18,
}


def diff(y, ref, maps):
    delta = y.astype(float) - ref
    _, index, counts = np.unique(maps, return_inverse=True, return_counts=True)
    sums = np.stack([np.bincount(index, row) for row in delta])
    rng = np.random.default_rng(49362)

    def samples(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=20000)

    seeds = samples(len(delta))
    maps_weight = samples(len(counts))
    dist = ((seeds @ sums) * maps_weight).sum(1) * 100 / (len(delta) * (maps_weight @ counts))
    lo, hi = np.quantile(dist, [0.025, 0.975])
    return dict(
        delta_pp=100 * delta.mean(),
        ci_lo=lo,
        ci_hi=hi,
        better_seeds=int((delta.sum(1) > 0).sum()),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
    )


def collect(root, group, verify):
    folder = root / ("official-" + group)
    settings = json.loads((folder / "settings.json").read_text())
    n = settings["worlds"]
    with np.load(folder / "initial.npz") as e:
        maps = e["maps"].reshape(n)
        assert np.isfinite(e["goals"]).all() and np.isfinite(e["xyz"]).all()
    with (folder / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == GROUPS[group], (group, len(rows))
    buckets = defaultdict(dict)
    for row in rows:
        teacher, seed, model = row["teacher"], int(row["seed"]), row["model"]
        name = f"{teacher}-{seed}-{model}"
        with np.load(folder / (name + ".npz")) as f:
            out = f["outcome"]
            assert out.shape == f["score"].shape == f["steps"].shape == (n,)
            assert (f["steps"] > 0).all() and np.isfinite(f["score"]).all()
            np.testing.assert_allclose(
                float(row["mean_return"]), f["score"].mean(), rtol=1e-6, atol=1e-5
            )
            assert int(row["worlds"]) == n
            keys = ("timeout", "success", "collision", "unstable", "invalid")
            assert np.bincount(out, minlength=5).tolist() == [int(row[k]) for k in keys]
            assert not (out == 4).any()
        key = (teacher, model)
        assert seed not in buckets[key]
        buckets[key][seed] = (out == 1, row)
        raw = f"{teacher}-{seed}-{model.split('-')[0]}.npz"
        paths = [root / "weights" / raw] if group == "pilot-eval" else []
        if verify:
            paths = [root / Path(src).name / raw for src in settings["inputs"]]
            assert any(path.is_file() for path in paths)
        for path in paths:
            if path.is_file():
                assert hashlib.sha256(path.read_bytes()).hexdigest() == row["checkpoint_sha256"]

    def matrix(key):
        return np.stack([v[0] for _, v in sorted(buckets[key].items())])

    for key, bucket in sorted(buckets.items()):
        teacher, model = key
        target = matrix(key)
        stats = {
            k: np.mean([float(r[k]) for _, r in bucket.values()])
            for k in ("command_mse", "v_r2", "clearance_r2", "distance_r2")
        }
        assert np.isfinite(list(stats.values())).all()
        suffix = "-linear" if model.endswith("-linear") else ""
        ref = "plain" if group == "aux-eval" else "actor"
        references = [ref + suffix]
        if model.split("-")[0] in ("intact", "sadl") and group != "aux-eval":
            references.append("control" + suffix)
        if model.split("-")[0] == "sadl":
            references.append("intact" + suffix)
        for baseline in references:
            base = (teacher, baseline)
            assert bucket.keys() == buckets[base].keys()
            yield dict(
                group=group,
                teacher=teacher,
                model=model,
                success=target.sum(),
                flights=target.size,
                pct=100 * target.mean(),
                **stats,
                ref=baseline,
                **diff(target, matrix(base), maps),
            )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=HERE / "evidence")
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), default=list(GROUPS))
    ap.add_argument(
        "--weights",
        action="store_true",
        help="Also check every original training export against CSV",
    )
    args = ap.parse_args()
    writer = None
    for group in args.groups:
        for row in collect(args.root, group, args.weights):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


if __name__ == "__main__":
    main()
