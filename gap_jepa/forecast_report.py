"""Check a development-only action chunk and body clearance ablation."""

import argparse
import hashlib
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


def collect(root: Path, outputs: Path, *, body: bool = False) -> None:
    """Store complete selection histories, deployment weights and the additional predictor."""
    root.mkdir(parents=True, exist_ok=True)
    order = tuple(vr.BODY) if body else ORDER
    logs = {}
    hashes = {}
    for name in order:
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
            if name in ("clearance", "body-jepa"):
                with np.load(src.with_suffix(".model.npz")) as model, np.load(src) as a:
                    for key in a.files:
                        if not key.startswith("check_"):
                            np.testing.assert_array_equal(a[key], model[key])
                    heads = {k: model[k] for k in model.files if k.startswith("forward.")}
                    if not body and heads["forward.frame_out"].shape != (128, 72):
                        raise ValueError("Missing three-step decoder")
                    np.savez_compressed(root / f"{name}-{seed}-predictor.npz", **heads)
    info = {
        "models": list(order),
        "seeds": report.SEEDS,
        "domain": report.DOMAIN,
        "splits": report.SPLITS,
        "trials": logs,
        "hashes": hashes,
        "probe": json.loads(
            (outputs / ("body" if body else "forecast") / "probe.json").read_text()
        ),
    }
    if body:
        axes = {}
        for f in sorted((outputs / "body-audit").glob("*.json")):
            axes.update(json.loads(f.read_text()))
        (root / "axes.json").write_text(
            json.dumps(axes, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    vr.collect_flights(root, outputs / ("body-eval" if body else "development"), info)
    if body:
        with (root / "manifest.sha256").open("a") as f:
            f.write(f"{report.digest(root / 'axes.json')}  axes.json\n")


def summarize(root: Path, previous: Path, *, matched: Path | None = None) -> dict:
    """Require matching episode IDs, training schedules, base actors and selected checkpoints."""
    for line in (root / "manifest.sha256").read_text().splitlines():
        sha, name = line.split()
        if report.digest(root / name) != sha:
            raise ValueError(f"Incorrect digest {name}")
    body = matched is not None
    order = tuple(vr.BODY) if body else ORDER
    meta = json.loads((root / "runs.json").read_text())
    if (
        meta["models"] != list(order)
        or meta["domain"] != list(report.DOMAIN)
        or meta["seeds"] != list(report.SEEDS)
        or meta["splits"] != list(report.SPLITS)
    ):
        raise ValueError("Incorrect axes")
    probe_arm = "hybrid" if body else "clearance"
    if sorted(meta["probe"]) != [f"{probe_arm}-{s}.model.npz" for s in report.SEEDS]:
        raise ValueError("Incomplete pilot probes")
    common = None
    for name in order:
        base = "crop-bc" if name.endswith("-bc") else "crop-jepa"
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
                or bool(cfg.get("body", False)) != body
                or cfg["aux"] != (0 if name.endswith(("-bc", "-no")) else 0.02)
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
    if matched is None:
        return vr.compare_flights(data, ORDER, PAIRS)
    baseline = json.loads((matched / "runs.json").read_text())
    for name in order:
        previous_name = "continue-jepa" if name == "body-no" else name.replace("body-", "continue-")
        for row, prior in zip(meta["trials"][name], baseline["trials"][previous_name], strict=True):
            if row["initial"] != prior["initial"]:
                raise ValueError("Unmatched start policy")
            for key in (
                "train",
                "pilot",
                "batch",
                "steps",
                "interval",
                "lr",
                "aux",
                "domain",
                "reserve",
                "exposure",
                "randomize",
                "mix",
                "seed",
                "straight",
                "resume_predictor",
            ):
                if key == "aux" and name == "body-no":
                    continue
                if row["args"][key] != prior["args"][key]:
                    raise ValueError(f"Unmatched {key}")
    for line in (matched / "manifest.sha256").read_text().splitlines():
        sha, name = line.split()
        if report.digest(matched / name) != sha:
            raise ValueError(f"Incorrect baseline digest {name}")
    with np.load(matched / "paired.npz") as old:
        for split in report.SPLITS:
            for suffix in ("_ids", "_family"):
                np.testing.assert_array_equal(data[split + suffix], old[split + suffix])
            for field in report.FIELDS:
                key = split + "_" + field
                data[key] = np.concatenate((data[key], old[key][:2]))
    axis = json.loads((root / "axes.json").read_text())
    for method in ("continue-jepa", "continue-bc", "body-jepa", "body-bc"):
        source = meta if method.startswith("body") else baseline
        if axis[method]["sha"] != source["hashes"][method]:
            raise ValueError("Wrong pose audit actor")
        for split in ("stress", "blind", "sealed"):
            for i, domain in enumerate(report.DOMAIN):
                index = (*order, *ORDER[:2]).index(method)
                values = data[split + "_success"][index, i, :5]
                measure = axis[method][split][str(domain)]
                if hashlib.sha256(values.tobytes()).hexdigest() != measure["outcomes"]:
                    raise ValueError(f"Pose audit differs {method}, {split}, {domain}")
    if tuple(baseline["models"][:2]) != ORDER[:2]:
        raise ValueError("Wrong baseline order")
    return vr.compare_flights(
        data,
        (*order, *ORDER[:2]),
        (
            ("body-jepa", "continue-jepa"),
            ("body-bc", "continue-bc"),
            ("body-jepa", "body-bc"),
            ("body-jepa", "body-no"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path)
    p.add_argument(
        "--matched",
        type=Path,
        help="Enable the body support comparison against this forecast archive",
    )
    p.add_argument("--previous", type=Path, default=vr.ROOT)
    p.add_argument("--collect", type=Path)
    p.add_argument("--json", type=Path)
    opts = p.parse_args()
    if opts.root is None:
        opts.root = ROOT if opts.matched is None else Path("flight/results/body")
    if opts.collect:
        collect(opts.root, opts.collect, body=opts.matched is not None)
    scores = summarize(opts.root, opts.previous, matched=opts.matched)
    if opts.json:
        opts.json.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    names = ORDER if opts.matched is None else (*vr.BODY, *ORDER[:2])
    print("split domain", *names)
    for split, group in scores.items():
        for domain, item in group.items():
            print(split, domain, *[x["count"] for x in item["single"]["metrics"].values()])
