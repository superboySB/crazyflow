"""Command line for training, physics evaluation, video and model checks."""

import argparse
import json
from pathlib import Path

import yaml

from crazyflow.calibration import load_calibration

from .report import BASELINES, TEST_SIZE, TRAINED


def main():
    """Dispatch the Docker entry point with shared vehicle calibration."""
    p = argparse.ArgumentParser(prog="./dani")
    p.add_argument(
        "mode",
        choices=[
            "train",
            "world",
            "mabptt",
            "diagnose",
            "evaluate",
            "resolution",
            "visibility",
            "stress",
            "benchmark",
            "search",
            "video",
            "explorer",
            "curves",
        ],
    )
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--model-params", default="config/vehicle.toml")
    p.add_argument("--controller-params", default="config/controller.toml")
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("outputs/report"))
    p.add_argument("--seeds", nargs="+", type=int, default=[31, 73, 211])
    p.add_argument("--batch", type=int)
    p.add_argument("--updates", type=int)
    p.add_argument("--shape", choices=["triangle", "square", "hexagon", "tetragon"])
    p.add_argument("--sensor", choices=["full", "stencil"])
    p.add_argument("--original", action="store_true")
    p.add_argument("--curriculum", nargs=2, type=int)
    p.add_argument(
        "--batches", nargs="+", type=int, default=[128, 512, 1024, 2048, 4096, 8192, 16384]
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--weights", type=Path, help="Read reward weights selected by search")
    p.add_argument("--candidates", type=int, default=20)
    p.add_argument("--count", type=int, default=TEST_SIZE)
    p.add_argument(
        "--groups", nargs="+", choices=(*BASELINES, *TRAINED), default=(*BASELINES, *TRAINED)
    )
    p.add_argument("--world", type=Path, default=Path("outputs/world"))
    p.add_argument("--cases", nargs="+", help="Video cases, e.g. mixed dense hexagon failure")
    p.add_argument("--data", type=Path, help="Read EPISODE and cost reports from this folder")
    args = p.parse_args()
    if args.root is None:
        args.root = {
            "train": Path("outputs/full"),
            "search": Path("outputs/search"),
            "mabptt": Path("outputs/mabptt"),
        }.get(args.mode, Path("release"))
    if args.config is None:
        args.config = Path("config") / (
            {"world": "mabptt.yaml", "mabptt": "mabptt.yaml", "search": "search.yaml"}.get(
                args.mode, "training.yaml"
            )
        )
    cfg = yaml.safe_load(args.config.read_text())
    for name in ("batch", "updates", "shape", "sensor", "curriculum"):
        if (value := getattr(args, name)) is not None:
            cfg[name] = value
    if args.original:
        cfg["aux"] = False
    if args.weights is not None:
        cfg["weights"] = json.loads(args.weights.read_text())["weights"]
        if (
            len(cfg["weights"]) != 4
            or min(cfg["weights"]) < 0
            or abs(sum(cfg["weights"]) - 1.0) > 1e-6
        ):
            p.error("Need four normalized nonnegative weights")
    tables = load_calibration(args.model_params, args.controller_params)
    if args.mode == "train":
        from .rl import train

        train(args.root, cfg, tables, args.seeds)
    elif args.mode == "world":
        from .world import train

        train(args.world, tables, cfg)
    elif args.mode == "mabptt":
        from .imagine import train

        train(args, cfg, tables)
    elif args.mode == "diagnose":
        from .diagnose import diagnose

        diagnose(args, tables)
    elif args.mode == "evaluate":
        from .report import evaluate

        evaluate(args, tables)
    elif args.mode == "resolution":
        from .resolution import audit

        audit(args, tables)
    elif args.mode == "visibility":
        from .visibility import audit

        audit(args, tables)
    elif args.mode == "stress":
        from .stress import stress

        stress(args, tables)
    elif args.mode == "explorer":
        from .explorer import explorer

        explorer(args, tables)
    elif args.mode == "video":
        from .video import make

        make(args, tables)
    elif args.mode == "search":
        from .search import sweep

        sweep(args, cfg, tables)
    elif args.mode == "benchmark":
        from .benchmark import measure

        measure(args, cfg, tables)
    elif args.mode == "curves":
        from .curves import draw

        draw(args)


if __name__ == "__main__":
    main()
