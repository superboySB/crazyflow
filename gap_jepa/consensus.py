"""Fixed, paired 5- and 10-actor means on a fresh slit challenge and three regressions."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from . import limit_data, narrow, report
from . import pulse as p

HASH = "86f71c73f929f44ae81cba9947d493f9d2a34b1408a62438a3f0e8e2ad4f8c96"
GROUPS = ("bank", "field", "bc", "jepa")
SINGLES = {f"{m}-{s}": narrow.path(m, s, release=True) for m in GROUPS for s in p.SEEDS}
VOTES = {f"{m}-5": [f"{m}-{s}" for s in p.SEEDS] for m in GROUPS}
VOTES["bc-10"] = VOTES["bank-5"] + VOTES["bc-5"]
VOTES["jepa-10"] = VOTES["field-5"] + VOTES["jepa-5"]
ORDER = list(SINGLES) + list(VOTES)
SPLITS = {"limit": 7403, "narrow": 6403, "wide": 5403, "previous": 4403}
DATA = {
    "limit": p.plans("limit"),
    "narrow": narrow.data("test"),
    "wide": p.plans("test"),
    "previous": p.plans("previous"),
}


def spec() -> dict:
    """Bind the models and fixed vote memberships before flying."""
    return dict(
        sha={m: report.digest(f) for m, f in SINGLES.items()},
        order=ORDER,
        votes=VOTES,
        splits=SPLITS,
        domains=list(p.DOMAIN),
        limit=HASH,
    )


def freeze(root: Path) -> dict:
    """Audit starts against previous training, validation and evaluation cohorts."""
    np.savez(DATA["limit"], **limit_data.plans())
    if report.digest(DATA["limit"]) != HASH:
        raise ValueError("Mismatched limit split")
    with np.load(DATA["limit"]) as d:
        pool = p.starts(d)
        if len(pool) != p.N:
            raise ValueError("Repeated start")
    paths = [p.plans(k) for k in ("train", "pilot", "previous", "test", "convex")]
    paths.extend(narrow.data(k) for k in ("train", "pilot", "test"))
    paths.extend(Path("trajectory/data") / f"{k}.npz" for k in ("flights", "pilot"))
    base = Path("outputs/osjg")
    more = [base / f"{k}.npz" for k in ("stress", "blind", "sealed", "sealed2")]
    more.extend(
        base / d / f"{k}.npz"
        for d in ("fresh", "tight", "wings", "pockets")
        for k in ("flights", "pilot")
    )
    paths.extend(f for f in more if f.exists())
    for f in paths:
        with np.load(f) as d:
            if not pool.isdisjoint(p.starts(d)):
                raise ValueError(f"Overlap {f}")
    record = spec() | dict(checked={str(f): report.digest(f) for f in paths})
    root.mkdir(parents=True, exist_ok=True)
    (root / "freeze.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def fly(root: Path) -> None:
    """Evaluate new closed loops, never votes over logged outcomes."""
    import jax
    import jax.numpy as jnp

    from flight import shapes

    from . import actor, ensemble

    frozen = freeze(root)
    single = jax.jit(partial(shapes.fly, size=p.BATCH, mode="gap"))
    nets = {m: actor.load(f) for m, f in SINGLES.items()}
    for m, v in VOTES.items():
        nets[m] = jax.tree.map(lambda *xs: jnp.stack(xs), *[nets[k] for k in v])
    arrays = {}
    for split, env in SPLITS.items():
        with np.load(DATA[split]) as data:
            for k in ("sample_id", "family"):
                arrays[split + "_" + k] = data[k]
            inputs = jax.device_put(
                {
                    k: data[k][:, :1] if k in ("pos", "vel") else data[k]
                    for k in ("pos", "vel", "vertices", "nverts")
                }
            )
        batches = [
            (
                jax.random.fold_in(jax.random.key(env), i),
                jax.tree.map(lambda x: x[i : i + p.BATCH], inputs),
            )
            for i in range(0, p.N, p.BATCH)
        ]
        keys = []
        for domain in p.DOMAIN:
            scores = []
            for name, net in nets.items():
                method = ensemble.fly if name in VOTES else single
                chunks = [
                    jax.device_get(method(net, key, batch, domain=domain)) for key, batch in batches
                ]
                scores.append(jax.tree.map(lambda *xs: np.concatenate(xs), *chunks))
            keys.append(jax.tree.map(lambda *xs: np.stack(xs), *scores))
            print(split, domain, "done", flush=True)
        for k in report.FIELDS:
            arrays[split + "_" + k] = np.stack([item[k] for item in keys])
    for k, v in spec().items():
        if frozen[k] != v:
            raise ValueError("Changed weights")
    np.savez_compressed(root / "paired.npz", **arrays)
    (root / "manifest.sha256").write_text(
        "".join(f"{report.digest(root / f)}  {f}\n" for f in ("freeze.json", "paired.npz"))
    )


def summary(root: Path) -> dict:
    """Recompute paired success intervals over the same 2048 starts for all arms."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        sha, f = line.split()
        if report.digest(root / f) != sha:
            raise ValueError(f"Changed {f}")
    frozen = json.loads((root / "freeze.json").read_text())
    for k, v in spec().items():
        if frozen[k] != v:
            raise ValueError(f"Changed specification {k}")
    idx = np.random.default_rng(321).integers(0, p.N, (4096, p.N), dtype=np.int32)
    result = {}
    with np.load(root / "paired.npz") as data:
        for split in SPLITS:
            np.testing.assert_array_equal(data[split + "_sample_id"], np.arange(p.N))
            families = data[split + "_family"]
            if split == "limit":
                np.testing.assert_array_equal(np.bincount(families - 31), [512] * 4)
            rows = {k: data[split + "_" + k] for k in report.FIELDS}
            if any(v.shape != (2, len(ORDER), p.N) for v in rows.values()):
                raise ValueError("Incomplete trajectories")
            recovered = rows["valid"] & rows["passed"] & ~rows["grounded"] & (rows["clearance"] > 0)
            np.testing.assert_array_equal(rows["success"], recovered)
            result[split] = {}
            for i, domain in enumerate(p.DOMAIN):
                groups = {m: [ORDER.index(f"{m}-{s}") for s in p.SEEDS] for m in GROUPS}
                groups.update({v: [ORDER.index(v)] for v in VOTES})
                stats = {}
                results = {}
                for name, ii in groups.items():
                    outcomes = rows["success"][i, ii]
                    results[name] = outcomes
                    clearance = rows["clearance"][i, ii]
                    stats[name] = dict(
                        success=int(outcomes.sum()),
                        n=outcomes.size,
                        by_actor=outcomes.sum(1).tolist(),
                        by_family={
                            str(k): int(outcomes[:, families == k].sum())
                            for k in np.unique(families)
                        },
                        contact=int((clearance <= 0).sum()),
                        incomplete=int((~rows["passed"][i, ii]).sum()),
                        grounded=int(rows["grounded"][i, ii].sum()),
                        invalid=int((~rows["valid"][i, ii]).sum()),
                        clearance_median_mm=float(
                            1000 * np.median(clearance[np.isfinite(clearance)])
                        ),
                    )
                pairs = [
                    ("field", "bank"),
                    ("jepa", "bc"),
                    ("field-5", "bank-5"),
                    ("jepa-5", "bc-5"),
                    ("jepa-10", "bc-10"),
                    ("jepa-10", "jepa-5"),
                    ("bc-10", "bc-5"),
                ]
                pairs.extend((m + "-5", m) for m in GROUPS)
                contrasts = {
                    a + " vs " + b: report.compare(results[a], results[b], idx) for a, b in pairs
                }
                result[split][str(domain)] = dict(metrics=stats, pairs=contrasts)
    return dict(seeds=list(p.SEEDS), resamples=4096, bootstrap_seed=321, results=result)


def main():
    """Run the preregistered protocol or reproduce its summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fly", "summary"))
    parser.add_argument("--root", type=Path)
    parser.add_argument("--json", type=Path)
    a = parser.parse_args()
    if a.stage == "fly":
        fly(a.root or Path("outputs/pulse/consensus"))
    else:
        out = json.dumps(summary(a.root or Path("flight/results/consensus")), indent=2) + "\n"
        if a.json:
            a.json.write_text(out)
        else:
            print(out)


if __name__ == "__main__":
    main()
