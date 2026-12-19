"""Lock the selected controllers, then re-fly a fresh batch of 2,048 independent starts."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import report
from . import visual_report as vr

N = 2048
BATCH = 256
ENV = 4403
SEED = 426058
BASE = ("original-bc", "mixed-bc", "wm-cem", "crop-jepa", "crop-bc")
NEW = (*vr.DEV, *vr.BODY)
VOTE = ("continue-jepa", "continue-bc", "body-jepa", "body-bc", "body-no")
METHODS = (*BASE, *NEW)
POLICIES = (*METHODS, *(f"{name}-vote" for name in VOTE))
PAIRS = (
    ("body-jepa", "continue-jepa"),
    ("body-bc", "continue-bc"),
    ("body-jepa", "body-no"),
    ("body-jepa", "body-bc"),
    ("body-jepa", "crop-jepa"),
    ("body-jepa", "mixed-bc"),
    ("body-jepa", "wm-cem"),
    ("clearance", "continue-jepa"),
)
ROOT = Path("flight/results/holdout")
SOURCE = Path("outputs/osjg/sealed3.npz")


def models(name: str, published: bool) -> list[Path]:
    """Use exact published actor bytes or the original training layout."""
    if name in BASE[:3]:
        if not published:
            return [report.weights(Path("outputs"), name, s) for s in report.SEEDS]
        if name == "original-bc":
            return [Path(f"flight/results/gc-rgb-nohist-long/bc-{s}.npz") for s in report.SEEDS]
        return [(report.ROOT if s == 61 else ROOT) / f"{name}-{s}.npz" for s in report.SEEDS]
    group = "forecast" if name in vr.DEV else "body" if name in vr.BODY else "spatial"
    return vr.paths(name, Path("flight/results") / group if published else None)


def specification(published: bool) -> dict:
    """Fix all seeds, controller hashes, geometry families and comparisons before evaluation."""
    hashes = {}
    for name in METHODS:
        inputs = models(name, published)
        if not published and name in NEW:
            for path in inputs:
                record = json.loads(path.with_suffix(".json").read_text())
                if record["history"][-1]["step"] != 480:
                    raise ValueError(f"Training incomplete {path}")
        hashes[name] = [report.digest(path) for path in inputs]
    return dict(
        actors=hashes,
        methods=list(METHODS),
        ensemble=list(VOTE),
        pairs=[list(p) for p in PAIRS],
        domain=list(report.DOMAIN),
        batch=BATCH,
        environment=ENV,
        shape_seed=SEED,
        count=N,
        seeds=list(report.SEEDS),
        families=list(range(19, 23)),
    )


def validate(spec: dict) -> None:
    """Guard against mixing conditions from different runs."""
    if set(spec["actors"]) != set(METHODS) or any(len(v) != 5 for v in spec["actors"].values()):
        raise ValueError("Missing actor")
    if (
        spec["methods"] != list(METHODS)
        or spec["domain"] != list(report.DOMAIN)
        or spec["ensemble"] != list(VOTE)
        or spec["seeds"] != list(report.SEEDS)
        or spec["families"] != list(range(19, 23))
        or (spec["environment"], spec["shape_seed"], spec["batch"], spec["count"])
        != (ENV, SEED, BATCH, N)
    ):
        raise ValueError("Altered evaluation conditions")


def evaluate(root: Path, group: str, published: bool, source: Path) -> None:
    """Use only positions, velocities and outlines from the generator. Never feed an annotation."""
    from functools import partial

    import jax

    from flight import cem, shapes

    from . import actor, ensemble

    manifest = json.loads((root / "frozen.json").read_text())
    if manifest != specification(published):
        raise ValueError("Policies changed after freeze")
    with np.load(source) as d:
        if int(d["shape_seed"]) != SEED or d["pos"].shape != (N, 1, 3):
            raise ValueError("Wrong reserved set")
        ids = d["sample_id"]
        family = d["family"]
        check_ids(ids, family)
        plans = jax.device_put({k: d[k] for k in ("pos", "vel", "vertices", "nverts")})
    subset = BASE if group == "base" else NEW if group == "new" else METHODS
    sim = {k: jax.jit(partial(shapes.fly, size=BATCH, mode=k)) for k in ("gap", "cem")}
    for name in subset:
        files = models(name, published)
        loader = cem if name == "wm-cem" else actor
        execute = sim["cem" if name == "wm-cem" else "gap"]
        jobs = [(name, [loader.load(f) for f in files], execute)]
        if name in VOTE:
            jobs.append((name + "-vote", [ensemble.load(files)], ensemble.fly))
        for label, params, fly in jobs:
            bins = []
            for domain in report.DOMAIN:
                runs = []
                for p in params:
                    parts = []
                    for i in range(0, N, BATCH):
                        key = jax.random.fold_in(jax.random.key(ENV), i)
                        batch = jax.tree.map(lambda a: a[i : i + BATCH], plans)
                        parts.append(jax.device_get(fly(p, key, batch, domain=domain)))
                    runs.append(jax.tree.map(lambda *u: np.concatenate(u), *parts))
                bins.append(jax.tree.map(lambda *u: np.stack(u), *runs))
            rows = jax.tree.map(lambda *u: np.stack(u), *bins)
            hashes = [report.digest(path) for path in files]
            if hashes != manifest["actors"][name]:
                raise ValueError(f"Actor changed {name}")
            np.savez_compressed(
                root / f"{label}.npz",
                **rows,
                method=label,
                sha=hashes,
                manifest=report.digest(root / "frozen.json"),
                ids=ids,
                family=family,
            )
            print("Saved", label, rows["success"].size, flush=True)


def check_ids(ids: np.ndarray, family: np.ndarray) -> None:
    """Enforce all starts and exactly one quarter per family."""
    np.testing.assert_array_equal(ids, np.arange(N))
    np.testing.assert_array_equal(np.unique(family), np.arange(19, 23))
    np.testing.assert_array_equal(np.unique(family, return_counts=True)[1], np.full(4, N // 4))


def collect(dest: Path, logs: Path, published: bool) -> None:
    """Join outcomes after all 55 actors and five independent ensembles finish."""
    spec = json.loads((logs / "frozen.json").read_text())
    if spec != specification(published):
        raise ValueError("Checkpoints changed")
    rows = {}
    for method in POLICIES:
        with np.load(logs / f"{method}.npz") as f:
            if str(f["method"]) != method or str(f["manifest"]) != report.digest(
                logs / "frozen.json"
            ):
                raise ValueError("Unmatched rows")
            np.testing.assert_array_equal(f["sha"], spec["actors"][method.removesuffix("-vote")])
            for key in ("ids", "family"):
                np.testing.assert_array_equal(f[key], rows.setdefault(key, f[key]))
            for key in report.FIELDS:
                rows[method + "_" + key] = f[key]
    check_ids(rows["ids"], rows["family"])
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "frozen.json").write_bytes((logs / "frozen.json").read_bytes())
    np.savez_compressed(dest / "paired.npz", **rows)
    if not published:
        for method in ("wm-cem", "mixed-bc"):
            for seed, src in zip(report.SEEDS, models(method, False), strict=True):
                if seed != 61:
                    (dest / f"{method}-{seed}.npz").write_bytes(src.read_bytes())
    names = [dest / "frozen.json", *sorted(dest.glob("*.npz"))]
    (dest / "manifest.sha256").write_text("".join(f"{report.digest(f)}  {f.name}\n" for f in names))


def check_results(rows: dict) -> None:
    """Recompute crossing, valid flight and physical success before aggregating."""
    check_ids(rows["ids"], rows["family"])
    for m in POLICIES:
        data = {k: rows[m + "_" + k] for k in report.FIELDS}
        if any(x.shape != (2, 1 if m.endswith("-vote") else 5, N) for x in data.values()):
            raise ValueError("Unexpected number of actors or episodes")
        if not data["valid"].all() or not np.isfinite(data["clearance"][data["crossed"]]).all():
            raise ValueError("Invalid episode")
        expected = data["crossed"] & data["passed"] & ~data["grounded"] & (data["clearance"] > 0)
        np.testing.assert_array_equal(data["success"], expected)


def summary(root: Path, published: bool) -> dict:
    """Summarize paired outcomes without requiring a JAX installation."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        sha, name = line.split()
        if report.digest(root / name) != sha:
            raise ValueError(f"Modified file {name}")
    spec = json.loads((root / "frozen.json").read_text())
    validate(spec)
    if spec != specification(published):
        raise ValueError("Policy digest mismatch")
    with np.load(root / "paired.npz") as f:
        rows = dict(f)
    check_results(rows)
    index = np.random.default_rng(321).integers(0, N, (4096, N), dtype=np.int32)
    result = {}
    for i, domain in enumerate(report.DOMAIN):
        stats = {}
        ok = {}
        for m in POLICIES:
            ok[m] = rows[m + "_success"][i]
            inside = rows[m + "_crossed"][i]
            margins = rows[m + "_clearance"][i][inside]
            stats[m] = dict(
                success=int(ok[m].sum()),
                total=ok[m].size,
                counts=ok[m].sum(-1).tolist(),
                by_family={str(k): int(ok[m][:, rows["family"] == k].sum()) for k in range(19, 23)},
                margin_mm_q05_q50=np.percentile(1000 * margins, [5, 50]).tolist(),
                contacts=int((margins <= 0).sum()),
                not_passed=int((~rows[m + "_passed"][i]).sum()),
                grounded=int(rows[m + "_grounded"][i].sum()),
            )
        pairs = {f"{a} minus {b}": report.compare(ok[a], ok[b], index) for a, b in PAIRS}
        for a, b in PAIRS:
            if a in VOTE and b in VOTE:
                pairs[f"{a}-vote minus {b}-vote"] = report.compare(
                    ok[a + "-vote"], ok[b + "-vote"], index
                )
        result[str(domain)] = dict(methods=stats, pairs=pairs)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "evaluate", "collect", "summary"))
    p.add_argument("--group", choices=("base", "new", "all"), default="all")
    p.add_argument("--logs", type=Path, default=Path("outputs/osjg/holdout"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--training", action="store_true", help="Use the original training layout")
    p.add_argument("--json", type=Path)
    opts = p.parse_args()
    published = not opts.training
    if opts.mode == "freeze":
        opts.logs.mkdir(exist_ok=True, parents=True)
        lock = opts.logs / "frozen.json"
        experiment = specification(published)
        if lock.exists() and json.loads(lock.read_text()) != experiment:
            raise ValueError("Different freeze in this output folder")
        lock.write_text(json.dumps(experiment, indent=2) + "\n")
    elif opts.mode == "evaluate":
        evaluate(opts.logs, opts.group, published, opts.source)
    else:
        if opts.mode == "collect":
            collect(opts.root, opts.logs, published)
        result = summary(opts.root, published)
        if opts.json:
            opts.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        for name in POLICIES:
            print(name, *[row["methods"][name]["success"] for row in result.values()])
