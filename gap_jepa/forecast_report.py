"""Check a development-only action chunk and body clearance ablation."""

import argparse
import json
from pathlib import Path

import numpy as np

from . import report
from . import visual_report as vr

ROOT = Path("flight/results/forecast")
ORDER = tuple(vr.DEV)
PAIRS = (
    ("clearance", "continue-jepa"),
    ("clearance", "continue-bc"),
    ("continue-jepa", "continue-bc"),
)


def collect(root: Path, outputs: Path) -> None:
    """Store complete selection histories, deployment weights and the additional predictor."""
    root.mkdir(parents=True, exist_ok=True)
    logs = {}
    hashes = {}
    for name in ORDER:
        logs[name] = []
        hashes[name] = []
        for seed, src in zip(report.SEEDS, vr.paths(name), strict=True):
            run = json.loads(src.with_suffix(".json").read_text())
            cfg = run["args"]
            chosen = max(run["history"], key=lambda h: (h["pilot"], h["clearance"]))
            run.update(selected=chosen["step"], initial=report.digest(Path(cfg["init"])))
            logs[name].append(run)
            hashes[name].append(report.digest(src))
            target = root / f"{name}-{seed}.npz"
            target.write_bytes(src.read_bytes())
            if name == "clearance":
                with np.load(src.with_suffix(".model.npz")) as model, np.load(src) as a:
                    for key in a.files:
                        if not key.startswith("check_"):
                            np.testing.assert_array_equal(a[key], model[key])
                    heads = {k: model[k] for k in model.files if k.startswith("forward.")}
                    if heads["forward.frame_out"].shape != (128, 72):
                        raise ValueError("Missing three-step decoder")
                    np.savez_compressed(root / f"{name}-{seed}-predictor.npz", **heads)
    info = {
        "models": list(ORDER),
        "seeds": report.SEEDS,
        "domain": report.DOMAIN,
        "splits": report.SPLITS,
        "trials": logs,
        "hashes": hashes,
        "probe": json.loads((outputs / "forecast" / "probe.json").read_text()),
    }
    vr.collect_flights(root, outputs / "development", info)


def summarize(root: Path, previous: Path) -> dict:
    """Require matching episode IDs, training schedules, base actors and selected checkpoints."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        sha, name = line.split()
        if report.digest(root / name) != sha:
            raise ValueError(f"Incorrect digest {name}")
    meta = json.loads((root / "runs.json").read_text())
    if (
        meta["models"] != list(ORDER)
        or meta["domain"] != list(report.DOMAIN)
        or meta["seeds"] != list(report.SEEDS)
        or meta["splits"] != list(report.SPLITS)
    ):
        raise ValueError("Incorrect axes")
    if sorted(meta["probe"]) != [f"clearance-{s}.model.npz" for s in report.SEEDS]:
        raise ValueError("Incomplete pilot probes")
    common = None
    for name in ORDER:
        base = "crop-bc" if name == "continue-bc" else "crop-jepa"
        for seed, src, row, digest in zip(
            report.SEEDS,
            vr.paths(name, root),
            meta["trials"][name],
            meta["hashes"][name],
            strict=True,
        ):
            if report.digest(src) != digest or row["initial"] != report.digest(
                previous / f"{base}-{seed}.npz"
            ):
                raise ValueError(f"Wrong actor or initial weight {src}")
            chosen = max(row["history"], key=lambda h: (h["pilot"], h["clearance"]))
            cfg = row["args"]
            if (
                cfg["seed"] != seed
                or cfg["steps"] != 480
                or row["history"][-1]["step"] != 480
                or chosen["step"] != row["selected"]
            ):
                raise ValueError(f"Incomplete or mis-selected run {src}")
            if (
                not cfg["spatial"]
                or cfg["aux"] != (0 if name == "continue-bc" else 0.02)
                or cfg.get("clearance_transition", 0) != (0.15 if name == "clearance" else 0)
            ):
                raise ValueError(f"Wrong auxiliary objective {src}")
            settings = {
                k: v
                for k, v in cfg.items()
                if k not in ("init", "name", "seed", "out", "aux", "clearance_transition")
            }
            if common is not None and common != settings:
                raise ValueError(f"Unmatched hyperparameters {src}")
            common = settings
    with np.load(root / "paired.npz") as f, np.load(previous / "paired.npz") as initial:
        data = dict(f)
        for split in report.SPLITS:
            for suffix in ("_ids", "_family"):
                np.testing.assert_array_equal(data[split + suffix], initial[split + suffix])
    return vr.compare_flights(data, ORDER, PAIRS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--previous", type=Path, default=vr.ROOT)
    p.add_argument("--collect", type=Path)
    p.add_argument("--json", type=Path)
    opts = p.parse_args()
    if opts.collect:
        collect(opts.root, opts.collect)
    scores = summarize(opts.root, opts.previous)
    if opts.json:
        opts.json.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print("split domain", *ORDER)
    for split, group in scores.items():
        for domain, item in group.items():
            print(split, domain, *[x["count"] for x in item["single"]["metrics"].values()])
