"""Reproduce the pursuit comparison in separate, auditable stages."""

import argparse
from pathlib import Path

import yaml

ALGORITHMS = ("mappo", "mabptt", "mappo-wm")


def main():
    parser = argparse.ArgumentParser(
        prog="./dani compare",
        description="Fit the world model, run paired training, then evaluate in Crazyflow.",
    )
    parser.add_argument("stage", choices=["world", *ALGORITHMS, "evaluate", "video", "curves"])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/ma"),
        help="Run directory, e.g. release/marl for bundled evaluation",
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
    if args.seeds and (args.stage not in ALGORITHMS or not set(args.seeds) <= set(cfg["seeds"])):
        parser.error("--seeds selects configured training seeds for one algorithm")
    if args.stage == "world":
        from .world import train

        model = cfg["model"]
        if model["train_worlds"] % model["valid_worlds"]:
            parser.error("train_worlds must be divisible by valid_worlds")
        train(model, args.root / "world")
    elif args.stage in ALGORITHMS:
        from .common import H
        from .train import train

        if H % cfg["mabptt"]["horizon"] or H * cfg["batch"] % cfg["mappo"]["minibatches"]:
            parser.error("Use whole gradient windows and minibatches")
        train(args, cfg)
    elif args.stage == "evaluate":
        from .report import holdout

        holdout(args, cfg)
    elif args.stage == "curves":
        from .report import curves

        curves(args, cfg)
    elif args.stage == "video":
        from .replay import record

        record(args, cfg)


if __name__ == "__main__":
    main()
