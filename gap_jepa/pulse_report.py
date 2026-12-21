"""Audit all individual flights and summarize paired changes with fixed training seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import pulse as p
from . import report


def published(spec: dict) -> list[str]:
    """Keep the top validation pair, strongest validation BC and seed 63 ablations."""
    selected = {spec["jepa"], spec["control"], spec["strongest_bc"]}
    return [f"{name}-{s}" for name in p.RECIPES for s in p.SEEDS if name in selected or s == 63]


def collect(root: Path) -> None:
    """Preserve frozen hashes, rollout identity and every primary flight outcome."""
    root.mkdir(parents=True, exist_ok=True)
    lock = p.WORK / "freeze.json"
    digest = report.digest(lock)
    spec = json.loads(lock.read_text())
    if p.specification() != spec:
        raise ValueError("Training results changed after controller selection")
    (root / "freeze.json").write_bytes(lock.read_bytes())
    for stem in published(spec):
        name, seed = stem.rsplit("-", 1)
        src = p.source(name, int(seed))
        (root / src.name).write_bytes(src.read_bytes())
        if name in p.MATCH:
            with np.load(src.with_suffix(".model.npz")) as full, np.load(src) as policy:
                for key in policy:
                    if not key.startswith("check_"):
                        np.testing.assert_array_equal(policy[key], full[key])
                np.savez_compressed(
                    root / f"{stem}-predictor.npz",
                    **{k: full[k] for k in full if k.startswith("forward.")},
                )
    arrays = {}
    for split in p.SPLITS:
        with np.load(p.plans(split)) as f:
            arrays[split + "_ids"] = f["sample_id"]
            arrays[split + "_family"] = f["family"] if "family" in f else f["nverts"]
        block = []
        for name in p.METHODS:
            with np.load(p.WORK / "logs" / f"{name}-{split}.npz") as rows:
                if (
                    str(rows["lock"]) != digest
                    or str(rows["method"]) != name
                    or str(rows["split"]) != split
                ):
                    raise ValueError("Unmatched run identity")
                np.testing.assert_array_equal(rows["seeds"], p.SEEDS)
                for k in ("ids", "family"):
                    np.testing.assert_array_equal(rows[k], arrays[split + "_" + k])
                block.append(
                    {
                        k: rows[k]
                        for k in rows
                        if k in (*report.FIELDS, "speed", "bank_deg", "wide_mm", "short_mm")
                    }
                )
        for k in block[0]:
            arrays[split + "_" + k] = np.stack([r[k] for r in block])
    np.savez_compressed(root / "paired.npz", **arrays)
    files = [root / "freeze.json", *sorted(root.glob("*.npz"))]
    (root / "manifest.sha256").write_text("".join(f"{report.digest(f)}  {f.name}\n" for f in files))


def check_rows(data: dict, methods: int = len(p.METHODS)) -> None:
    """Require every episode, recompute exact physical success and reject invalid flights."""
    if any(a.shape != (methods, 2, 5, p.N) for a in data.values()):
        raise ValueError("Unexpected rollout axes")
    if not data["valid"].all() or not np.isfinite(data["clearance"][data["crossed"]]).all():
        raise ValueError("Invalid simulation")
    expected = data["crossed"] & data["passed"] & ~data["grounded"] & (data["clearance"] > 0)
    if not np.array_equal(data["success"], expected):
        raise ValueError("Incorrect success label")


def selection(root: Path, spec: dict) -> None:
    """Recheck that checkpoint selection depends only on per-seed validation."""
    if (
        spec["methods"] != list(p.METHODS)
        or spec["splits"] != p.SPLITS
        or spec["seeds"] != list(p.SEEDS)
        or spec["domain"] != list(p.DOMAIN)
    ):
        raise ValueError("Changed protocol")
    if spec["archives"]["test"]["sha"] != p.DATA_HASH:
        raise ValueError("Unexpected held-out data")
    scores = {}
    for name, records in spec["records"].items():
        scores[name] = 0
        for s, row in zip(p.SEEDS, records, strict=True):
            best = max(row["history"], key=lambda r: (r["pilot"], r["clearance"]))
            if (
                row["selected"] != best["step"]
                or row["args"]["seed"] != s
                or row["history"][-1]["step"] != p.STEPS
            ):
                raise ValueError("Incorrect pilot selection")
            if row["initial_sha"] != spec["sha"]["initial"][s - 61]:
                raise ValueError("Initial policy mismatch")
            scores[name] += best["pilot"]
    if (
        scores != spec["scores"]
        or max(p.MATCH, key=scores.get) != spec["jepa"]
        or p.MATCH[spec["jepa"]] != spec["control"]
        or max(p.MATCH.values(), key=scores.get) != spec["strongest_bc"]
    ):
        raise ValueError("Model choice differs from validation")
    for stem in published(spec):
        m, s = stem.rsplit("-", 1)
        if report.digest(root / f"{stem}.npz") != spec["sha"][m][int(s) - 61]:
            raise ValueError("Wrong published controller")


def compare(a: np.ndarray, b: np.ndarray, index: np.ndarray) -> dict:
    """Bootstrap by scene and report each seed's difference separately."""
    result = report.compare(a, b, index)
    delta = a.sum(1) - b.sum(1)
    result["net_by_seed"] = delta.tolist()
    return result


def summarize(root: Path) -> dict:
    """Compute physical metrics for all matched conditions and ablations."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        digest, name = line.split()
        if report.digest(root / name) != digest:
            raise ValueError(f"Modified result {name}")
    spec = json.loads((root / "freeze.json").read_text())
    selection(root, spec)
    with np.load(root / "paired.npz") as f:
        dataset = dict(f)
    primary = spec["jepa"]
    pairs = [
        *p.MATCH.items(),
        (primary, spec["strongest_bc"]),
        (primary, "initial"),
        (primary, "mixed-bc"),
        (primary, "wm-cem"),
        ("bank", "bc"),
        ("guidance", "bc"),
        ("field", "jepa"),
        ("transit", "jepa"),
    ]
    return measure(spec, dataset, pairs, first_family=23)


def measure(spec: dict, dataset: dict, pairs: list, *, first_family: int) -> dict:
    """Compare policies on exactly the episode and seed axes specified by the freeze."""
    primary = spec["jepa"]
    index = np.random.default_rng(321).integers(0, p.N, (4096, p.N), dtype=np.int32)
    results = {}
    for split in spec["splits"]:
        data = {k[len(split) + 1 :]: v for k, v in dataset.items() if k.startswith(split + "_")}
        ids = data.pop("ids")
        family = data.pop("family")
        if len(np.unique(ids)) != p.N:
            raise ValueError("Repeated scene")
        if split == "test":
            np.testing.assert_array_equal(np.bincount(family - first_family), [512] * 4)
        check_rows(data, len(spec["methods"]))
        results[split] = {}
        for j, domain in enumerate(p.DOMAIN):
            metrics = {}
            ok = {}
            for i, m in enumerate(spec["methods"]):
                rows = {k: a[i, j] for k, a in data.items()}
                good = ok[m] = rows["success"]
                crossed = rows["crossed"]
                margin = rows["clearance"][crossed]
                metric = dict(
                    count=int(good.sum()),
                    total=good.size,
                    by_seed=good.sum(1).tolist(),
                    by_family={
                        str(f): [int(good[:, family == f].sum()), int(good[:, family == f].size)]
                        for f in np.unique(family)
                    },
                    contact=int((margin <= 0).sum()),
                    not_passed=int((~rows["passed"]).sum()),
                    ground=int(rows["grounded"].sum()),
                    margin_mm_q05_q50=np.percentile(margin * 1000, [5, 50]).tolist(),
                )
                for k in ("speed", "bank_deg", "wide_mm", "short_mm"):
                    if k in rows:
                        metric[k + "_q50_q90"] = np.percentile(rows[k][crossed], [50, 90]).tolist()
                metrics[m] = metric
            results[split][str(domain)] = dict(
                metrics=metrics,
                pairs={
                    f"{a} minus {b}": compare(ok[a], ok[b], index) for a, b in dict.fromkeys(pairs)
                },
            )
    return dict(
        jepa=primary,
        matched_bc=spec["control"],
        best_bc=spec["strongest_bc"],
        validation=spec["scores"],
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=p.ROOT)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.root)
    summary = summarize(args.root)
    if args.json:
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Selected by pilot", summary["jepa"], summary["matched_bc"], summary["best_bc"])
    print("Split/domain", *p.METHODS)
    for name, table in summary["results"].items():
        for dom, row in table.items():
            print(name, dom, *[r["count"] for r in row["metrics"].values()])
