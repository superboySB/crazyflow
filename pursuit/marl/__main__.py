"""Reproduce the pursuit comparison in separate, auditable stages."""

import argparse
from pathlib import Path

import yaml

ALGORITHMS = ("mappo", "mabptt", "mappo-wm", "mabptt-full", "supermimic", "direct")


def main():
    parser = argparse.ArgumentParser(
        prog="./dani compare",
        description="Fit the world model, run paired training, then evaluate in Crazyflow.",
    )
    parser.add_argument(
        "stage",
        choices=[
            "world",
            *ALGORITHMS,
            "evaluate",
            "evaluate-full",
            "video",
            "curves",
            "curves-full",
        ],
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/ma"),
        help="Run directory, e.g. release/marl for bundled evaluation",
    )
    parser.add_argument(
        "--world", type=Path, help="Trained world directory, defaults to ROOT/world"
    )
    parser.add_argument("--config", type=Path, default=Path("config/marl.yaml"))
    parser.add_argument("--seeds", nargs="+", type=int, help="Subset of training seeds to run")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/ma-report"),
        help="Where to write scores, curves and videos",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.world is None:
        args.world = args.root / "world"
    if args.stage in ("mabptt-full", "evaluate-full"):
        from .common import H

        cfg["mabptt"]["horizon"] = H
    if args.seeds and (args.stage not in ALGORITHMS or not set(args.seeds) <= set(cfg["seeds"])):
        parser.error("--seeds selects configured training seeds for one algorithm")
    if args.stage == "world":
        from .world import train

        model = cfg["model"]
        if model["train_worlds"] % model["valid_worlds"]:
            parser.error("train_worlds must be divisible by valid_worlds")
        train(model, args.world)
    elif args.stage in ALGORITHMS:
        from .common import H
        from .train import train

        if H % cfg["mabptt"]["horizon"] or H * cfg["batch"] % cfg["mappo"]["minibatches"]:
            parser.error("Use whole gradient windows and minibatches")
        if args.stage in ("supermimic", "direct"):
            if "online" not in cfg:
                parser.error("Use --config config/extended.yaml with the online methods")
            if cfg["online"]["warmup"] >= cfg["updates"] or not 1 <= cfg["online"]["horizon"] <= H:
                parser.error("Invalid warmup or window length")
        train(args, cfg)
    elif args.stage in ("evaluate", "evaluate-full"):
        from .report import holdout

        holdout(args, cfg)
    elif args.stage == "curves":
        from .report import curves

        curves(args, cfg)
    elif args.stage == "curves-full":
        from .report import horizon_curves

        horizon_curves(args, cfg)
    elif args.stage == "video":
        from .replay import record

        record(args, cfg)


if __name__ == "__main__":
    main()
