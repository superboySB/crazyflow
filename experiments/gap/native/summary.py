"""Audit native camera trials and report paired cluster intervals."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def paired(y, baseline):
    delta = y.astype(float) - baseline
    rng = np.random.default_rng(37422)
    n, m = delta.shape
    seeds = rng.multinomial(n, np.full(n, 1 / n), size=20000)
    scenes = rng.multinomial(m, np.full(m, 1 / m), size=20000)
    sample = ((seeds @ delta) * scenes).sum(1) * 100 / (n * m)
    return dict(
        diff_pp=100 * delta.mean(),
        wins=int((delta > 0).sum()),
        losses=int((delta < 0).sum()),
        positive_seeds=int((delta.sum(1) > 0).sum()),
        ci95=np.quantile(sample, [0.025, 0.975]).tolist(),
    )


def load(folder, weights):
    data = []
    for file in sorted(folder.glob("part*.npz")):
        with np.load(file) as f:
            row = dict(f)
            assert not row["mask"][:, 0].any()
            seed = int(row["training"][0]) if "training" in row else 911
            assert np.isfinite(row["first"]).all()
            for mode in [k.removesuffix("-success") for k in row if k.endswith("-success")]:
                ref = "weight10" if mode in ("clean", "hold") else mode
                path = weights / f"seed{seed}-{ref}.npz"
                assert (row[mode + "-sha"] == hashlib.sha256(path.read_bytes()).hexdigest()).all()
                assert row[mode + "-valid"].all()
                assert row[mode + "-success"].shape == (len(row["mask"]),)
            data.append(row)
    return data


def summarize(data):
    methods = [k.removesuffix("-success") for k in data[0] if k.endswith("-success")]
    for row in data[1:]:
        for k in ("initial", "first", "seed", "mask", "roll", "clean-success", "hold-success"):
            if k in row:
                np.testing.assert_array_equal(data[0][k], row[k])
    success = {k: np.stack([r[k + "-success"] for r in data]) for k in methods}
    return dict(
        models=len(data),
        scenes=len(data[0]["roll"]),
        missing=int(data[0]["mask"].sum()),
        per_model={k: arr.sum(1).tolist() for k, arr in success.items()},
        counts={k: int(v.sum()) for k, v in success.items()},
        treatment_vs_reference={
            v + "-vs-" + k: paired(success[v], success[k])
            for v, k in (
                ("weight10", "hold"),
                ("weight10", "image1"),
                ("weight10", "weight0"),
                ("weight10", "bc4"),
                ("bc4hidden", "bc4"),
                ("bc4hidden", "bc4image"),
                ("weight10", "image03"),
                ("combined10", "image1"),
                ("weight10", "bc4image"),
            )
            if v in methods and k in methods
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("initial", type=Path, nargs="?", default=HERE / "evidence/initial")
    ap.add_argument("suite", type=Path, nargs="?", default=HERE / "evidence/suite")
    ap.add_argument("replica", type=Path, nargs="?", default=HERE / "evidence/replica")
    ap.add_argument("fresh", type=Path, nargs="?", default=HERE / "evidence/fresh")
    ap.add_argument("--weights", type=Path, default=HERE / "weights")
    args = ap.parse_args()
    data = load(args.initial, args.weights)
    assert len(data) == 8 and all(len(d["seed"]) == 64 for d in data)
    assert len(set(np.concatenate([d["seed"] for d in data]))) == 32
    full = {k: np.concatenate([d[k] for d in data]) for k in data[0]}
    result = {"initial": summarize([full])}
    if args.suite.is_dir():
        suite = load(args.suite, args.weights)
        assert len(suite) == 12
        for i, d in enumerate(suite):
            assert (d["training"] == 911 + i // 2).all() and (d["iid"] == bool(i % 2)).all()
            assert len(d["seed"]) == 192
            np.testing.assert_array_equal(d["initial"], suite[0]["initial"])
            np.testing.assert_array_equal(d["clean-success"], suite[0]["clean-success"])
        result.update(periodic=summarize(suite[::2]), iid=summarize(suite[1::2]))
    if args.replica.is_dir():
        replica = load(args.replica, args.weights)
        assert len(replica) == 12
        for i, d in enumerate(replica):
            assert (d["training"] == 911 + i // 2).all() and (d["iid"] == bool(i % 2)).all()
            assert len(d["seed"]) == 512
            np.testing.assert_array_equal(d["initial"], replica[0]["initial"])
            assert set(d["seed"]) == set(range(690159, 690191))
        result.update(
            replica_periodic=summarize(replica[::2]), replica_iid=summarize(replica[1::2])
        )
    if args.fresh.is_dir():
        shards = load(args.fresh, args.weights)
        assert len(shards) == 24
        fresh = []
        for i in range(12):
            d = {k: np.concatenate([shards[i][k], shards[i + 12][k]]) for k in shards[i]}
            assert (d["training"] == 921 + i // 2).all() and (d["iid"] == bool(i % 2)).all()
            assert len(d["seed"]) == 1024
            assert set(d["seed"]) == set(range(709613, 709677))
            np.testing.assert_array_equal(
                d["initial"], fresh[0]["initial"] if fresh else d["initial"]
            )
            fresh.append(d)
        result.update(fresh_periodic=summarize(fresh[::2]), fresh_iid=summarize(fresh[1::2]))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
