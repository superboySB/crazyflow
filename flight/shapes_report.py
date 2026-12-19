"""Audit paired disturbances and independently reproduce every nominal success bit."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from gap_jepa.report import compare

# Telemetry directory, model directory, nominal score prefix, model filename prefix.
GROUPS = {
    "original-bc": ("orig", "gc-rgb-nohist-long", "shapes/original", "bc"),
    "mixed-bc": ("mixbc", "shapes/mixbc", "shapes/mixbc", "bc"),
    "proposal": ("proposal", "shapes/cem", "shapes/proposal", "cem"),
    "wm-cem": ("wm", "shapes/cem", "shapes/planner", "cem"),
    "bc-closed": ("closed", "osjg/mixed", "osjg/mixed", "bc"),
    "jepa-closed": ("jepa", "osjg/mixed", "osjg/mixed", "hybrid"),
    "bc-tight": ("bc-tight", "osjg/refined", "osjg/refined", "bc"),
    "jepa-tight": ("refined", "osjg/refined", "osjg/refined", "hybrid"),
    "bc-robust": ("bc-robust", "osjg/robust", "osjg/robust", "bc"),
    "robust-no": ("robust-no", "osjg/robust-no", "osjg/robust-no", "hybrid"),
    "jepa-robust": ("robust", "osjg/robust", "osjg/robust", "hybrid"),
    "bc-wing": ("bc-wing", "osjg/wing", "osjg/wing", "bc"),
    "jepa-wing": ("jepa-wing", "osjg/wing", "osjg/wing", "hybrid"),
    "bc-extra": ("bc-extra", "osjg/motion", "osjg/motion", "bc"),
    "jepa-extra": ("jepa-extra", "osjg/motion", "osjg/motion", "hybrid"),
    "motion": ("motion", "osjg/motion", "osjg/motion", "motion"),
}
COMPARISONS = {
    "jepa-robust": ("bc-robust", "robust-no", "jepa-tight"),
    "jepa-wing": ("bc-wing", "jepa-robust"),
    "motion": ("bc-extra", "jepa-extra", "jepa-wing", "jepa-robust"),
}
SPLITS = ("orig", "heldout", "stress")
DOMAINS = (0.25, 1.0)
SEEDS = tuple(range(61, 66))
METRICS = (
    "cross_speed",
    "end_speed",
    "peak_rate",
    "end_rate",
    "peak_tilt",
    "end_tilt",
    "command_rms",
    "thrust_rms",
)
FLAGS = ("success", "crossed", "passed", "grounded", "contact")


def pilot(root: Path) -> dict:
    """Confirm the search penalty using only paired validation flights."""
    with np.load(root / "pilot.npz") as pilot:
        ids = pilot["sample_id"]
    if len(ids) != 1024 or len(np.unique(ids)) != 1024:
        raise ValueError("Incomplete pilot set")
    sweep = {}
    for penalty in (-1, 0.025, 0.15, 0.5, 1.5):
        wins = []
        for seed in SEEDS:
            with np.load(root / f"tune{penalty}-pilot/cem-{seed}.npz") as d:
                np.testing.assert_array_equal(d["sample_id"], ids)
                if (
                    d["penalty"] != penalty
                    or d["seed"] != 402
                    or d["shape_seed"] != 5832
                    or not d["valid"].all()
                ):
                    raise ValueError("Incorrect pilot comparison")
                wins.append(int(d["success"].sum()))
        sweep[str(penalty)] = wins
    if max(sweep, key=lambda x: sum(sweep[x])) != "0.025":
        raise ValueError("CEM penalty does not match pilot selection")
    return sweep


def read(
    path: Path, reference: Path, ids: np.ndarray, model_sha: str, split: str, domain: float
) -> dict:
    """The scorer sees only initial conditions, matching the full nominal plan replay."""
    with np.load(path) as archive:
        d = dict(archive)
    np.testing.assert_array_equal(d["sample_id"], ids)
    if (
        d["model_sha"] != model_sha
        or d["split"] != split
        or d["domain"] != domain
        or d["seed"] != 403
    ):
        raise ValueError(f"Wrong model, task or seed: {path}")
    if not d["valid"].all() or not np.isfinite(d["clearance"][d["crossed"]]).all():
        raise ValueError(f"Invalid flight: {path}")
    if not all(np.isfinite(d[m]).all() for m in METRICS):
        raise ValueError(f"Non-finite telemetry: {path}")
    d["contact"] = d["crossed"] & (d["clearance"] <= 0)
    np.testing.assert_array_equal(
        d["success"], d["crossed"] & d["passed"] & ~d["grounded"] & ~d["contact"]
    )
    if domain == 0.25:
        with np.load(reference) as src:
            expected_seed = {"orig": -1, "heldout": 5834, "stress": 653921}[split]
            if (
                src["seed"] != 403
                or src["domain"] != domain
                or src["batch"] != 256
                or src["shape_seed"] != expected_seed
            ):
                raise ValueError(f"Nominal simulation mismatch: {reference}")
            if "sha256" in src and src["sha256"] != model_sha:
                raise ValueError(f"Nominal checkpoint mismatch: {reference}")
            for key in ("sample_id", "success", "passed", "crossed", "grounded", "valid"):
                np.testing.assert_array_equal(src[key], d[key], err_msg=f"{path}: {key}")
    return d


def effects(success: np.ndarray, model: str) -> dict:
    """Compare one controller on paired starts, keeping the five seeds together."""
    indices = np.random.default_rng(321).integers(0, 2048, (4096, 2048), dtype=np.int32)
    methods = list(GROUPS)
    result = {}
    for j, split in enumerate(SPLITS):
        for k, domain in enumerate(DOMAINS):
            row = {}
            current = success[methods.index(model), j, k]
            baseline = ("original-bc", "mixed-bc", "wm-cem") + COMPARISONS[model]
            for name in baseline:
                other = success[methods.index(name), j, k]
                data = compare(current, other, indices)
                data["failure_reduction"] = (
                    float(1 - (~current).sum() / (~other).sum()) if not other.all() else None
                )
                row[name] = data
            result[f"{split}-{domain}"] = row
    return result


def collect(root: Path, out: Path) -> None:
    """Record per-episode flags and distribution summaries across matched seeds."""
    with np.load("trajectory/data/test.npz") as test:
        ids = test["sample_id"]
    if len(ids) != 2048 or len(np.unique(ids)) != 2048:
        raise ValueError("Expected 2048 distinct test IDs")
    shapes = root / "shapes"
    timing = json.loads((shapes / "timing.json").read_text())
    hashes = {}
    rows = {}
    size = (len(GROUPS), len(SPLITS), len(DOMAINS), len(SEEDS), len(ids))
    flags = {k: np.empty(size, dtype=bool) for k in FLAGS}
    for i, (name, (tag, models, nominal, arm)) in enumerate(GROUPS.items()):
        hashes[name] = [
            hashlib.sha256((root / models / f"{arm}-{seed}.npz").read_bytes()).hexdigest()
            for seed in SEEDS
        ]
        for j, split in enumerate(SPLITS):
            for k, domain in enumerate(DOMAINS):
                d = []
                for n, seed in enumerate(SEEDS):
                    path = shapes / f"robust/{tag}/{arm}-{seed}-{split}-{domain}.npz"
                    ref = root / f"{nominal}-{split}/{arm}-{seed}.npz"
                    row = read(path, ref, ids, hashes[name][n], split, domain)
                    for key in FLAGS:
                        flags[key][i, j, k, n] = row[key]
                    d.append(row)
                metrics = {m: np.concatenate([r[m] for r in d]) for m in METRICS}
                data = {key: int(v[i, j, k].sum()) for key, v in flags.items()}
                data["success_by_seed"] = flags["success"][i, j, k].sum(-1).tolist()
                data["median_p95"] = {
                    m: np.percentile(v, [50, 95]).round(6).tolist() for m, v in metrics.items()
                }
                rows.setdefault(f"{split}-{domain}", {})[name] = data
    for field, name in (("bc", "original-bc"), ("jepa", "jepa-closed"), ("cem", "wm-cem")):
        if timing["sha256"][field] != hashes[name][0]:
            raise ValueError("Timing used another model")
    result = dict(
        n_per_cell=len(SEEDS) * len(ids),
        timing=timing,
        model_sha256=hashes,
        pilot_success=pilot(shapes),
        paired=rows,
        paired_effects={model: effects(flags["success"], model) for model in COMPARISONS},
    )
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "robustness.npz",
        sample_id=ids,
        methods=list(GROUPS),
        splits=SPLITS,
        domains=DOMAINS,
        seeds=SEEDS,
        **flags,
    )
    result["sha256"] = hashlib.sha256((out / "robustness.npz").read_bytes()).hexdigest()
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for comparison, arms in rows.items():
        print(comparison, [d["success"] for d in arms.values()])


def check(root: Path) -> None:
    """Recompute counts without checkpoints or GPU from the released per-episode flags."""
    summary = json.loads((root / "summary.json").read_text())
    path = root / "robustness.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != summary["sha256"]:
        raise ValueError("Damaged robustness records")
    with np.load(path) as file:
        rows = dict(file)
    with np.load("trajectory/data/test.npz") as test:
        np.testing.assert_array_equal(rows["sample_id"], test["sample_id"])
    for key, expected in (
        ("methods", list(GROUPS)),
        ("splits", SPLITS),
        ("domains", DOMAINS),
        ("seeds", SEEDS),
    ):
        np.testing.assert_array_equal(rows[key], expected)
    np.testing.assert_array_equal(
        rows["success"], rows["crossed"] & rows["passed"] & ~rows["grounded"] & ~rows["contact"]
    )
    for i, name in enumerate(GROUPS):
        counts = []
        for j, split in enumerate(SPLITS):
            for k, domain in enumerate(DOMAINS):
                saved = summary["paired"][f"{split}-{domain}"][name]
                for flag in FLAGS:
                    if saved[flag] != rows[flag][i, j, k].sum():
                        raise ValueError(f"Inconsistent {flag} count for {name}")
                np.testing.assert_array_equal(
                    saved["success_by_seed"], rows["success"][i, j, k].sum(-1)
                )
                counts.append(saved["success"])
        print(name, *counts)
    for model in COMPARISONS:
        for tag, row in effects(rows["success"], model).items():
            for name, data in row.items():
                for key, value in data.items():
                    if value is not None:
                        np.testing.assert_allclose(
                            summary["paired_effects"][model][tag][name][key], value
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/shapes/report"))
    parser.add_argument("--check", type=Path, nargs="?", const=Path("flight/results/shapes"))
    args = parser.parse_args()
    if args.check:
        check(args.check)
    else:
        collect(args.root, args.out)
        check(args.out)
