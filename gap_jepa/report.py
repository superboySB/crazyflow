"""Create and verify a compact paired study of action-conditioned gap flight."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = ("orig", "test", "heldout", "stress", "blind", "sealed")
CONTROLS = {
    "original-bc": "gc-rgb-nohist-long",
    "original-jepa": "gc-rgb-action-long",
    "nonconvex-bc": "shapes/bc",
    "mixed-bc": "shapes/mixbc",
    "wm-cem": "shapes/cem",
}
SEEDS = tuple(range(61, 66))
# First six groups are standard and newly trained demonstration controls.
METHODS = {
    "original-bc": ("shapes/original", "bc"),
    "original-jepa": ("shapes/original", "hybrid"),
    "nonconvex-bc": ("shapes/trained", "bc"),
    "mixed-bc": ("shapes/mixbc", "bc"),
    "proposal": ("shapes/proposal", "cem"),
    "wm-cem": ("shapes/planner", "cem"),
    "bc-closed": ("osjg/mixed", "bc"),
    "jepa-closed": ("osjg/mixed", "hybrid"),
    "no-online": ("osjg/no-online", "hybrid"),
    "jepa-tight": ("osjg/refined", "hybrid"),
    "bc-tight": ("osjg/refined", "bc"),
    "jepa-robust": ("osjg/robust", "hybrid"),
    "bc-robust": ("osjg/robust", "bc"),
    "robust-no": ("osjg/robust-no", "hybrid"),
    "early": ("osjg/robust/low", "hybrid"),
    "early-no": ("osjg/robust-no/low", "hybrid"),
    "jepa-wing": ("osjg/wing", "hybrid"),
    "bc-wing": ("osjg/wing", "bc"),
    "motion": ("osjg/motion", "motion"),
    "jepa-extra": ("osjg/motion", "hybrid"),
    "bc-extra": ("osjg/motion", "bc"),
}
PAIRINGS = [
    ("wm-cem", "proposal"),
    ("jepa-closed", "original-bc"),
    ("jepa-closed", "original-jepa"),
    ("jepa-closed", "mixed-bc"),
    ("jepa-closed", "wm-cem"),
    ("jepa-closed", "bc-closed"),
    ("jepa-closed", "no-online"),
    ("jepa-tight", "original-bc"),
    ("jepa-tight", "mixed-bc"),
    ("jepa-tight", "wm-cem"),
    ("jepa-tight", "jepa-closed"),
    ("jepa-tight", "bc-tight"),
    ("jepa-robust", "robust-no"),
    ("jepa-robust", "bc-robust"),
    ("jepa-robust", "wm-cem"),
    ("jepa-robust", "mixed-bc"),
    ("jepa-robust", "jepa-tight"),
    ("early", "early-no"),
    ("jepa-wing", "bc-wing"),
    ("jepa-wing", "jepa-robust"),
    ("jepa-wing", "wm-cem"),
    ("jepa-wing", "mixed-bc"),
    ("motion", "jepa-extra"),
    ("motion", "bc-extra"),
    ("motion", "jepa-wing"),
    ("motion", "wm-cem"),
    ("motion", "mixed-bc"),
    ("jepa-extra", "bc-extra"),
    ("jepa-extra", "jepa-wing"),
]
FIELDS = ("success", "valid", "crossed", "passed", "grounded", "clearance")
ROOT = Path("flight/results/osjg")
ENSEMBLES = ("jepa-robust", "bc-robust", "jepa-wing", "bc-wing")
DOMAIN = (0.25, 1.0)
ENVIRONMENT = {"blind": 1403, "sealed": 2403}
SHAPE_SEEDS = (-1, 5833, 5834, 653921, 704936, 684122)


def digest(path: Path) -> str:
    """Hash files without depending on the local git checkout."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights(data: Path, name: str, seed: int) -> Path:
    """Resolve one controller in the training tree."""
    folder, arm = METHODS[name]
    folder = CONTROLS.get("wm-cem" if name == "proposal" else name, folder)
    return data / folder / f"{arm}-{seed}.npz"


def collect(data: Path, root: Path) -> None:
    """Pack the authoritative rows and validate every trajectory pairing and checkpoint choice."""
    root.mkdir(parents=True, exist_ok=True)
    with np.load("trajectory/data/test.npz") as plans:
        ids = plans["sample_id"]
    arrays = {"sample_id": ids}
    info = {}
    for split, shape_seed in zip(SPLITS, SHAPE_SEEDS, strict=True):
        target_ids = np.arange(2048) if split in ENVIRONMENT else ids
        arrays[split + "_id"] = target_ids
        rows = []
        for name, (folder, arm) in METHODS.items():
            records = []
            for seed in SEEDS:
                result = data / f"{folder}-{split}" / f"{arm}-{seed}.npz"
                with np.load(result) as f:
                    if (
                        int(f["seed"]) != ENVIRONMENT.get(split, 403)
                        or int(f["batch"]) != 256
                        or float(f["domain"]) != 0.25
                    ):
                        raise ValueError(f"Wrong simulation in {result}")
                    if f["mode"] != (
                        "cem" if arm == "cem" else ("gap" if folder.startswith("osjg") else "bc")
                    ):
                        raise ValueError(f"Wrong actor mode in {result}")
                    if int(f["shape_seed"]) != shape_seed:
                        raise ValueError(f"Wrong geometry seed in {result}")
                    if arm == "cem":
                        penalty = float(f["penalty"])
                        expected = -1.0 if name == "proposal" else 0.025
                        if (
                            penalty != expected
                            or info.setdefault(name + "_penalty", penalty) != penalty
                        ):
                            raise ValueError(f"Inconsistent search in {result}")
                    if "sha256" in f and str(f["sha256"]) != digest(weights(data, name, seed)):
                        raise ValueError(f"Checkpoint mismatch: {result}")
                    np.testing.assert_array_equal(f["sample_id"], target_ids)
                    np.testing.assert_array_equal(
                        arrays.setdefault("family_" + split, f["family"]), f["family"]
                    )
                    records.append({k: f[k] for k in FIELDS})
            rows.append(records)
        for k in FIELDS:
            arrays[split + "_" + k] = np.stack([[e[k] for e in group] for group in rows])
        for method in ENSEMBLES:
            wanted = [digest(weights(data, method, seed)) for seed in SEEDS]
            for domain in DOMAIN:
                tag = f"{method}-{split}-{domain}"
                with np.load(data / f"osjg/vote/{tag}.npz") as v:
                    if (
                        int(v["shape_seed"]) != shape_seed
                        or int(v["seed"]) != ENVIRONMENT.get(split, 403)
                        or float(v["domain"]) != domain
                    ):
                        raise ValueError(f"Inconsistent paired ensemble {tag}")
                    np.testing.assert_array_equal(v["sha256"], wanted)
                    np.testing.assert_array_equal(v["sample_id"], target_ids)
                    for key in FIELDS:
                        arrays[tag + "_" + key] = v[key]
    np.savez_compressed(root / "paired.npz", **arrays)
    info["methods"] = list(METHODS)
    info["seeds"] = list(SEEDS)
    info["splits"] = list(SPLITS)
    info["geometry"] = dict(zip(SPLITS, SHAPE_SEEDS, strict=True))
    info["simulation"] = {s: ENVIRONMENT.get(s, 403) for s in SPLITS}
    info["batch"] = 256
    info["domain"] = 0.25
    info["ensemble_domains"] = list(DOMAIN)
    runs = {}
    for name in (
        "bc-closed",
        "jepa-closed",
        "no-online",
        "jepa-tight",
        "bc-tight",
        "jepa-robust",
        "bc-robust",
        "robust-no",
        "jepa-wing",
        "bc-wing",
        "motion",
        "jepa-extra",
        "bc-extra",
    ):
        folder, arm = METHODS[name]
        runs[name] = []
        for seed in SEEDS:
            src = data / folder / f"{arm}-{seed}.npz"
            stats = json.loads(src.with_suffix(".json").read_text())
            args = stats["args"]
            if args["seed"] != seed or args["steps"] != stats["history"][-1]["step"]:
                raise ValueError(f"Interrupted training in {src}")
            has_jepa = name.startswith("jepa") or name == "motion"
            if args.get("kinematics", 0) != (0.20 if name == "motion" else 0):
                raise ValueError(f"Unexpected motion supervision in {src}")
            if args["aux"] != (0.02 if has_jepa else 0):
                raise ValueError(f"Wrong objective in {src}")
            chosen = max(stats["history"], key=lambda r: (r["pilot"], r["clearance"]))
            actor_name = f"{name}-{seed}.npz"
            if (
                has_jepa
                or name == "bc-extra"
                or name in ENSEMBLES
                or (name.startswith("bc") and seed == 61)
            ):
                (root / actor_name).write_bytes(src.read_bytes())
            if has_jepa:
                with np.load(src) as f, np.load(src.with_suffix(".model.npz")) as full:
                    for k in f.files:
                        if not k.startswith("check_"):
                            np.testing.assert_array_equal(full[k], f[k])
                    np.savez_compressed(
                        root / f"{name}-{seed}-predictor.npz",
                        **{k: full[k] for k in full.files if k not in f.files},
                    )
            if name in ("jepa-robust", "robust-no"):
                kind = "early" if name == "jepa-robust" else "early-no"
                info.setdefault("early80", {}).setdefault(kind, []).append(
                    digest(weights(data, kind, seed))
                )
            runs[name].append(
                dict(
                    seed=seed,
                    actor_sha256=digest(src),
                    init_sha256=digest(Path(args["init"])),
                    chosen=chosen["step"],
                    pilot=chosen["pilot"],
                    history=stats["history"],
                    args=args,
                )
            )
    for a, b in zip(runs["jepa-closed"], runs["no-online"], strict=True):
        if a["init_sha256"] != b["init_sha256"]:
            raise ValueError("Not the same initialized actor")
    for name in ("jepa-tight", "bc-tight", "jepa-robust", "bc-robust", "robust-no"):
        parent = "bc-closed" if name.startswith("bc-") else "jepa-closed"
        for ref, stage in zip(runs[parent], runs[name], strict=True):
            if ref["actor_sha256"] != stage["init_sha256"]:
                raise ValueError("New curriculum not initialized from the selected mixed policy")
    for name in ("jepa-wing", "bc-wing"):
        for ref, stage in zip(runs[name.replace("wing", "robust")], runs[name], strict=True):
            if ref["actor_sha256"] != stage["init_sha256"]:
                raise ValueError("Incorrect wing initialization")

    for name in ("motion", "jepa-extra", "bc-extra"):
        parent = "bc-wing" if name == "bc-extra" else "jepa-wing"
        for ref, stage in zip(runs[parent], runs[name], strict=True):
            if ref["actor_sha256"] != stage["init_sha256"]:
                raise ValueError("Incorrect motion initialization")

    def training_settings(d: dict) -> dict:
        return {
            k: v
            for k, v in d.items()
            if k not in ("aux", "out", "name", "init", "randomize", "kinematics")
            or k == "randomize"
            and v
        }

    for pair in (
        ("jepa-robust", "robust-no"),
        ("jepa-closed", "no-online"),
        ("jepa-closed", "bc-closed"),
        ("jepa-tight", "bc-tight"),
        ("jepa-robust", "bc-robust"),
        ("jepa-wing", "bc-wing"),
        ("motion", "jepa-extra"),
        ("motion", "bc-extra"),
    ):
        for a, b in zip(runs[pair[0]], runs[pair[1]], strict=True):
            if training_settings(a["args"]) != training_settings(b["args"]):
                raise ValueError(f"Unmatched training settings for {pair}")
    controls = {}
    for method, folder in CONTROLS.items():
        arm = METHODS[method][1]
        controls[method] = []
        for seed in SEEDS:
            src = data / folder / f"{arm}-{seed}.npz"
            controls[method].append(
                {
                    "seed": seed,
                    "actor_sha256": digest(src),
                    "training": json.loads(src.with_suffix(".json").read_text()),
                }
            )
            if seed == 61 and method in ("wm-cem", "mixed-bc"):
                (root / f"{method}-{seed}.npz").write_bytes(src.read_bytes())
    info["controls"] = controls
    info["runs"] = runs
    info["probes"] = {
        f: json.loads((data / "osjg" / f / "probe.json").read_text())
        for f in ("mixed", "refined", "robust", "wing", "motion")
    }
    (root / "selection.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    paths = [root / "selection.json", *sorted(root.glob("*.npz"))]
    (root / "manifest.sha256").write_text("".join(f"{digest(p)}  {p.name}\n" for p in paths))


def validate(data: dict[str, np.ndarray]) -> None:
    """Require complete matched rollouts and reconstruct success independently."""
    if len(np.unique(data["sample_id"])) != 2048:
        raise ValueError("Duplicate or missing test cases")
    for split in SPLITS:
        ids = data[split + "_id"]
        if len(np.unique(ids)) != 2048 or (
            split not in ENVIRONMENT and not np.array_equal(ids, data["sample_id"])
        ):
            raise ValueError("Mismatched scene IDs")
        rows = {k: data[split + "_" + k] for k in FIELDS}
        if any(v.shape != (len(METHODS), len(SEEDS), 2048) for v in rows.values()):
            raise ValueError("Incorrect cohort size")
        if not rows["valid"].all() or not np.isfinite(rows["clearance"][rows["crossed"]]).all():
            raise ValueError("Invalid trajectories")
        recovered = rows["crossed"] & rows["passed"] & ~rows["grounded"] & (rows["clearance"] > 0)
        if not np.array_equal(rows["success"], recovered):
            raise ValueError("Incorrect outcome")


def compare(a: np.ndarray, b: np.ndarray, indices: np.ndarray) -> dict:
    """Bootstrap whole initial conditions with the five paired seeds kept together."""
    diff = a.astype(float) - b.astype(float)
    samples = diff.mean(axis=0)[indices].mean(axis=1)
    return {
        "delta_pp": float(100 * diff.mean()),
        "ci95_pp": np.percentile(samples * 100, [2.5, 97.5]).tolist(),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def summarize(root: Path) -> dict:
    """Verify release files and compute success, clearance and paired differences."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        sha, file = line.split()
        if digest(root / file) != sha:
            raise ValueError(f"Modified file {file}")
    info = json.loads((root / "selection.json").read_text())
    if (
        info["methods"] != list(METHODS)
        or info["seeds"] != list(SEEDS)
        or info["splits"] != list(SPLITS)
    ):
        raise ValueError("Order mismatch")
    for method, runs in info["runs"].items():
        for seed, row in zip(SEEDS, runs, strict=True):
            history = row["history"]
            chosen = max(history, key=lambda r: (r["pilot"], r["clearance"]))
            if (
                seed != row["seed"]
                or row["chosen"] != chosen["step"]
                or row["pilot"] != chosen["pilot"]
                or row["args"]["steps"] != history[-1]["step"]
            ):
                raise ValueError(f"Invalid validation selection for {method}")
            if (
                method.startswith("jepa")
                or method in ("motion", "bc-extra")
                or method in ENSEMBLES
                or (method.startswith("bc") and seed == 61)
            ):
                if digest(root / f"{method}-{seed}.npz") != row["actor_sha256"]:
                    raise ValueError("Incorrect deployment weights")
    with np.load(root / "paired.npz") as f:
        data = dict(f)
    validate(data)
    result = {}
    indices = np.random.default_rng(321).integers(0, 2048, (4096, 2048), dtype=np.int32)
    for split in SPLITS:
        all_success = data[split + "_success"]
        family = data["family_" + split]
        table = {}
        for i, name in enumerate(METHODS):
            success = all_success[i]
            margin = data[split + "_clearance"][i]
            crossed = data[split + "_crossed"][i]
            table[name] = {
                "count": int(success.sum()),
                "total": int(success.size),
                "rate": float(success.mean()),
                "by_seed": success.sum(1).tolist(),
                "q05_q50_mm": np.percentile(margin[crossed] * 1000, [5, 50]).tolist(),
                "nonpositive": int((crossed & (margin <= 0)).sum()),
                "not_passed": int((~data[split + "_passed"][i]).sum()),
                "grounded": int(data[split + "_grounded"][i].sum()),
                "families": {
                    str(k): [int(success[:, family == k].sum()), int(success[:, family == k].size)]
                    for k in np.unique(family)
                },
            }
        pairs = {}
        for a, b in PAIRINGS:
            pairs[f"{a} minus {b}"] = compare(
                all_success[list(METHODS).index(a)], all_success[list(METHODS).index(b)], indices
            )
        votes = {}
        for domain in DOMAIN:
            cases = {}
            for name in ENSEMBLES:
                key = f"{name}-{split}-{domain}_"
                v = {k: data[key + k] for k in FIELDS}
                if v["success"].shape != (2048,) or not v["valid"].all():
                    raise ValueError(f"Invalid ensemble {key}")
                mask = v["crossed"]
                margin = v["clearance"]
                if not np.isfinite(margin[mask]).all():
                    raise ValueError(f"Invalid margin {key}")
                success = v["success"]
                np.testing.assert_array_equal(
                    success, mask & v["passed"] & ~v["grounded"] & (margin > 0)
                )
                cases[name] = {
                    "count": int(success.sum()),
                    "total": int(success.size),
                    "rate": float(success.mean()),
                    "nonpositive": int((mask & (margin <= 0)).sum()),
                    "not_passed": int((~v["passed"]).sum()),
                    "grounded": int(v["grounded"].sum()),
                    "q05_q50_mm": np.percentile(margin[mask] * 1000, [5, 50]).tolist(),
                }
                if domain == 0.25:
                    cases[name]["gain_over_mean_pp"] = 100 * (
                        float(success.mean()) - table[name]["rate"]
                    )
                if name.startswith("jepa"):
                    other = data[key.replace("jepa-", "bc-") + "success"]
                    cases[name]["versus_bc"] = compare(success[None, :], other[None, :], indices)
            votes[str(domain)] = cases
        result[split] = dict(metrics=table, pairs=pairs, ensemble=votes)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collect", type=Path)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if args.collect:
        collect(args.collect, args.root)
    scores = summarize(args.root)
    if args.json:
        args.json.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    for split, t in scores.items():
        print(split, {m: d["count"] for m, d in t["metrics"].items()})
