"""Preserve selected epochs and scalar training data for the released navigation models."""

import argparse
import json
from pathlib import Path

from scripts.room_suite import ROOT, setting
from scripts.summarize_room import check, digest, read

FAMILIES = ("proxy", "proxy-bc", "rate", "rate-bc")


def collect(args):
    out = {}
    for family in FAMILIES:
        recipe, asset, *_ = setting(family)
        for seed in range(3):
            path = (
                (args.multirate if recipe.startswith("rate") else args.original)
                / recipe
                / f"wp-{seed}"
            )
            config = read(path / "config.json")
            curve = [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]
            out[f"{asset}/wp-{seed}"] = {
                "config": {
                    k: config[k]
                    for k in (
                        "kind",
                        "seed",
                        "compass",
                        "dual",
                        "lr",
                        "batch",
                        "epochs",
                        "steps",
                        "trainable",
                        "features",
                        "mirror",
                        "labels",
                        "centered",
                        "siglip_text",
                    )
                },
                "multirate": config.get("multirate", False),
                "epochs": [{k: r[k] for k in ("epoch", "step", "train", "val")} for r in curve],
                "selected": read(path / "selected.json"),
            }
    return out


def verify(report, exports=None):
    shared = {}
    check(len(report) == 12, "Expected four training recipes, three seeds each")
    for family in FAMILIES:
        recipe, asset, *_ = setting(family)
        scores = []
        for seed in range(3):
            name = f"{asset}/wp-{seed}"
            item = report[name]
            cfg = item["config"]
            saved = exports / recipe / f"wp-{seed}" if exports else ROOT / "assets" / name
            sel = read(saved / "selected.json")
            training = item["selected"]
            check(
                cfg["seed"] == training["seed"] == sel["seed"] == seed
                and cfg["kind"] == ("metric_bc" if family.endswith("-bc") else "metric_jepa")
                and item["multirate"] == recipe.startswith("rate"),
                name,
            )
            for k, v in cfg.items():
                if k not in ("kind", "seed"):
                    check(shared.setdefault(k, v) == v, f"Different {k}")
            epochs = item["epochs"]
            check(
                [e["step"] for e in epochs] == list(range(472, 3777, 472))
                and len(epochs) == cfg["epochs"]
                and cfg["steps"] == 3776,
                "Different update counts",
            )
            for i, record in enumerate(epochs, 1):
                val = record["val"]
                expected = (
                    0.5 * val["mean_error_m"]
                    + 0.3 * val["start_error_m"]
                    + 0.2 * val["near_error_m"]
                )
                check(
                    val["episodes"] == 140
                    and val["frames"] == 5614
                    and abs(val["selection"] - expected) < 1e-6
                    and record["epoch"] == i,
                    "Invalid validation",
                )
            best = min(epochs, key=lambda r: r["val"]["selection"])
            check(
                sel["epoch"] == training["epoch"] == best["epoch"]
                and abs(sel["val_selection_m"] - best["val"]["selection"]) < 1e-5
                and sel["training_sha256"] == training["sha256"]
                and digest(saved / "best.pt") == sel["sha256"],
                f"Selection mismatch {name}",
            )
            scores.append(sel["val_selection_m"])
        print(recipe, "validation", round(sum(scores) / len(scores), 6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=Path("/nav/runs/dec21/upper"))
    p.add_argument("--multirate", type=Path, default=Path("/nav/runs/dec21/upper"))
    p.add_argument("--output", type=Path, help="Build scalar data from training runs")
    p.add_argument("--exports", type=Path, help="Check retrained models in this export directory")
    p.add_argument("--report", type=Path, default=ROOT / "reports/training.json")
    args = p.parse_args()
    data = collect(args) if args.output else read(args.report)
    verify(data, args.exports)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
