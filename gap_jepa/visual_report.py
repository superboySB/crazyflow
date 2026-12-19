"""Audit and summarize the expanded-observation ablation without loading JAX."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import report

OLD = ("jepa-wing", "bc-wing", "jepa-extra", "bc-extra")
GROUPS = {
    "retrain-jepa": ("retrain", "hybrid"),
    "retrain-bc": ("retrain", "bc"),
    "crop-jepa": ("crop", "hybrid"),
    "crop-bc": ("crop", "bc"),
    "crop-no": ("crop-no", "hybrid"),
}
ORDER = (*OLD, *GROUPS)
BODY = {"body-jepa": "hybrid", "body-bc": "bc", "body-no": "no"}
DEV = {"continue-jepa": "hybrid", "continue-bc": "bc", "clearance": "clearance"}
ROOT = Path("flight/results/spatial")
PAIRS = (
    ("crop-jepa", "retrain-jepa"),
    ("crop-bc", "retrain-bc"),
    ("crop-jepa", "crop-bc"),
    ("crop-jepa", "crop-no"),
    ("crop-jepa", "jepa-extra"),
    ("crop-jepa", "jepa-wing"),
    ("retrain-jepa", "jepa-extra"),
)


def paths(name: str, release: Path | None = None) -> list[Path]:
    """Resolve either the training copy or the published weights."""
    if release:
        base = report.ROOT if name in OLD else release
        return [base / f"{name}-{s}.npz" for s in report.SEEDS]
    if name in BODY:
        return [Path(f"outputs/osjg/body/{BODY[name]}-{s}.npz") for s in report.SEEDS]
    if name in DEV:
        return [Path(f"outputs/osjg/forecast/{DEV[name]}-{s}.npz") for s in report.SEEDS]
    if name in OLD:
        return [report.weights(Path("outputs"), name, s) for s in report.SEEDS]
    folder, arm = GROUPS[name]
    return [Path(f"outputs/osjg/{folder}/{arm}-{s}.npz") for s in report.SEEDS]


def collect(root: Path, outputs: Path) -> None:
    """Check the selection rule, initialization, image features, and all paired episode IDs."""
    root.mkdir(exist_ok=True, parents=True)
    logs = {}
    hashes = {}
    common = None
    for name in ORDER:
        actors = paths(name)
        hashes[name] = [report.digest(f) for f in actors]
        if name in OLD:
            continue
        logs[name] = []
        source = "bc-extra" if name.endswith("-bc") else "jepa-extra"
        for seed, src, init in zip(report.SEEDS, actors, paths(source), strict=True):
            run = json.loads(src.with_suffix(".json").read_text())
            cfg = run["args"]
            pilot = run["history"]
            if cfg["seed"] != seed or cfg["steps"] != 840 or pilot[-1]["step"] != 840:
                raise ValueError(f"Incomplete run {src}")
            if report.digest(Path(cfg["init"])) != report.digest(init):
                raise ValueError(f"Wrong initialization {src}")
            if cfg["aux"] != (0.02 if name.endswith("-jepa") else 0.0):
                raise ValueError(f"Wrong objective {src}")
            spatial = name.startswith("crop")
            if bool(cfg.get("spatial", False)) != spatial:
                raise ValueError(f"Wrong image input {src}")
            settings = {
                k: v
                for k, v in cfg.items()
                if k not in ("init", "name", "seed", "out", "aux", "spatial")
            }
            if common is not None and common != settings:
                raise ValueError(f"Different optimizer or domain settings {src}")
            common = settings
            selected = max(pilot, key=lambda h: (h["pilot"], h["clearance"]))
            run.update(selected=selected["step"], initial=report.digest(init))
            logs[name].append(run)
            target = root / f"{name}-{seed}.npz"
            target.write_bytes(src.read_bytes())
            with np.load(src) as f:
                if f["image.weight"].shape != (32, 1472 if spatial else 960) or np.any(
                    f["action.weight"] != 0
                ):
                    raise ValueError(f"Incorrect input shape {src}")
                if name.endswith("-jepa"):
                    with np.load(src.with_suffix(".model.npz")) as model:
                        for k in f:
                            if not k.startswith("check_"):
                                np.testing.assert_array_equal(f[k], model[k])
                        np.savez_compressed(
                            root / f"{name}-{seed}-predictor.npz",
                            **{k: model[k] for k in model.files if k.startswith("forward.")},
                        )
    for a, b in (
        ("retrain-jepa", "crop-jepa"),
        ("retrain-bc", "crop-bc"),
        ("crop-no", "crop-jepa"),
    ):
        for x, y in zip(logs[a], logs[b], strict=True):
            if x["initial"] != y["initial"]:
                raise ValueError("Unmatched initialization")
    probes = {m: json.loads((outputs / m / "probe.json").read_text()) for m in ("retrain", "crop")}
    info = {
        "models": list(ORDER),
        "seeds": report.SEEDS,
        "domain": report.DOMAIN,
        "splits": report.SPLITS,
        "hashes": hashes,
        "trials": logs,
        "probes": probes,
    }
    collect_flights(root, outputs / "visual", info)


def collect_flights(root: Path, logs: Path, info: dict) -> None:
    """Join per-model outcomes by initial state, with domain and actor identity checks."""
    hashes = info["hashes"]
    records = {}
    with np.load("trajectory/data/test.npz") as plans:
        ids = plans["sample_id"]
    for split, shape_seed in zip(report.SPLITS, report.SHAPE_SEEDS, strict=True):
        rows = []
        for method in info["models"]:
            file = logs / f"{method}-{split}.npz"
            with np.load(file) as d:
                if (
                    str(d["method"]) != method
                    or str(d["split"]) != split
                    or int(d["shape_seed"]) != shape_seed
                    or int(d["seed"]) != report.ENVIRONMENT.get(split, 403)
                ):
                    raise ValueError(f"Wrong pairing {file}")
                np.testing.assert_array_equal(d["domain"], report.DOMAIN)
                np.testing.assert_array_equal(d["sha"], hashes[method])
                target_ids = np.arange(2048) if split in report.ENVIRONMENT else ids
                np.testing.assert_array_equal(d["sample_id"], target_ids)
                records[split + "_ids"] = target_ids
                np.testing.assert_array_equal(
                    d["family"], records.setdefault(split + "_family", d["family"])
                )
                rows.append({k: d[k] for k in report.FIELDS})
        for k in report.FIELDS:
            records[split + "_" + k] = np.stack([r[k] for r in rows])
    np.savez_compressed(root / "paired.npz", **records)
    info_file = root / "runs.json"
    info_file.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    files = [info_file, *sorted(root.glob("*.npz"))]
    (root / "manifest.sha256").write_text("".join(f"{report.digest(f)}  {f.name}\n" for f in files))


def verify(rows: dict[str, np.ndarray], n_methods: int = len(ORDER)) -> None:
    """Recheck both the physical outcome and the effective counts."""
    if any(x.shape != (n_methods, 2, 6, 2048) for x in rows.values()):
        raise ValueError("Unexpected model, domain, policy, or initial state count")
    if not rows["valid"].all() or not np.isfinite(rows["clearance"][rows["crossed"]]).all():
        raise ValueError("Invalid flight")
    success = rows["crossed"] & rows["passed"] & ~rows["grounded"] & (rows["clearance"] > 0)
    if not np.array_equal(success, rows["success"]):
        raise ValueError("Invalid success code")


def summarize(root: Path, previous: Path) -> dict:
    """Compare single-policy means and ensemble flights under matching dynamics."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        sha, name = line.split()
        if report.digest(root / name) != sha:
            raise ValueError(f"Modified archive {name}")
    info = json.loads((root / "runs.json").read_text())
    if (
        info["models"] != list(ORDER)
        or info["domain"] != list(report.DOMAIN)
        or info["seeds"] != list(report.SEEDS)
        or info["splits"] != list(report.SPLITS)
    ):
        raise ValueError("Incorrect axes")
    for method in ORDER:
        base = previous if method in OLD else root
        for seed, expected in zip(report.SEEDS, info["hashes"][method], strict=True):
            if report.digest(base / f"{method}-{seed}.npz") != expected:
                raise ValueError("Incorrect deployment actor")
            if method not in OLD:
                record = info["trials"][method][seed - 61]
                chosen = max(record["history"], key=lambda h: (h["pilot"], h["clearance"]))
                if record["selected"] != chosen["step"] or record["args"]["seed"] != seed:
                    raise ValueError("Incorrect checkpoint choice")
    with np.load(root / "paired.npz") as f:
        data = dict(f)
    with np.load(previous / "paired.npz") as f:
        old = {k: f[k] for k in f if k.endswith("_success") or k.endswith("_id")}
    for split in report.SPLITS:
        np.testing.assert_array_equal(data[split + "_ids"], old[split + "_id"])
        for method in OLD:
            prior = old[split + "_success"][list(report.METHODS).index(method)]
            np.testing.assert_array_equal(
                prior, data[split + "_success"][ORDER.index(method), 0, :5]
            )
    return compare_flights(data, ORDER, PAIRS)


def compare_flights(data: dict, order: tuple, pairs: tuple) -> dict:
    """Compute paired confidence intervals for each condition and controller type."""
    indices = np.random.default_rng(321).integers(0, 2048, (4096, 2048), dtype=np.int32)
    summary = {}
    for split in report.SPLITS:
        family = data[split + "_family"]
        full = {k: data[split + "_" + k] for k in report.FIELDS}
        verify(full, len(order))
        summary[split] = {}
        for i, domain in enumerate(report.DOMAIN):
            values = {}
            for label, group in (("single", slice(0, 5)), ("ensemble", slice(5, 6))):
                rows = {k: a[:, i, group] for k, a in full.items()}
                metrics = {}
                comparisons = {}
                for j, method in enumerate(order):
                    ok = rows["success"][j]
                    margin = rows["clearance"][j]
                    crossed = rows["crossed"][j]
                    metrics[method] = {
                        "count": int(ok.sum()),
                        "total": ok.size,
                        "by_seed": ok.sum(-1).tolist(),
                        "q05_q50_mm": np.percentile(margin[crossed] * 1000, [5, 50]).tolist(),
                        "contact": int(((margin <= 0) & crossed).sum()),
                        "not_passed": int((~rows["passed"][j]).sum()),
                        "grounded": int(rows["grounded"][j].sum()),
                        "families": {
                            str(f): [int(ok[:, family == f].sum()), ok[:, family == f].size]
                            for f in np.unique(family)
                        },
                    }
                for a, b in pairs:
                    comparisons[a + " minus " + b] = report.compare(
                        rows["success"][order.index(a)], rows["success"][order.index(b)], indices
                    )
                values[label] = {"metrics": metrics, "pairs": comparisons}
            summary[split][str(domain)] = values
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--previous", type=Path, default=report.ROOT)
    p.add_argument("--collect", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if args.collect:
        collect(args.root, args.collect)
    result = summarize(args.root, args.previous)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("split domain", *ORDER)
    for split, scores in result.items():
        for domain, value in scores.items():
            print(split, domain, *[row["count"] for row in value["single"]["metrics"].values()])
