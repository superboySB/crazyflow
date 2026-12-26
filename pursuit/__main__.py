"""Command line interface."""

import argparse
from pathlib import Path

import yaml


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    train = actions.add_parser("train")
    train.add_argument("--model-params", default="config/vehicle.toml")
    train.add_argument("--controller-params", default="config/controller.toml")
    train.add_argument("--output", type=Path, default=Path("outputs/train"))
    train.add_argument("--config", type=Path, default=Path("config/training.yaml"))
    train.add_argument(
        "--guidance-only", action="store_true", help="Reuse OUTPUT/tracking/best.npz"
    )
    train.add_argument("--smoke", action="store_true", help="Run two updates of each stage")
    chart = actions.add_parser("curves")
    chart.add_argument("--run", type=Path, default=Path("release"))
    chart.add_argument("--output", type=Path, default=Path("outputs/training.png"))
    for action in ["evaluate", "video"]:
        cmd = actions.add_parser(action)
        cmd.add_argument("--checkpoint", type=Path, default=Path("release/guidance/best.npz"))
        cmd.add_argument("--output", type=Path, default=Path("outputs") / action)
        cmd.add_argument("--seed", type=int, default=914521)
        if action == "evaluate":
            cmd.add_argument("--per-scene", type=int, default=128)
        else:
            cmd.add_argument(
                "--suite",
                choices=["nominal", "jitter", "stress", "rotated", "grid", "vector"],
                default="stress",
            )
            cmd.add_argument(
                "--scene", choices=["all", "wall", "narrow_gap", "random", "passage"], default="all"
            )
            cmd.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    if args.action == "train":
        from crazyflow.calibration import load_calibration

        from . import learning

        cfg = yaml.safe_load(args.config.read_text())
        if args.smoke:
            cfg["tracking"].update(batch=8, updates=2, horizon=10)
            cfg["guidance"].update(pairs=4, updates=2, validation=16)
            if args.output == Path("outputs/train"):
                args.output = Path("outputs/smoke")
        if not args.guidance_only:
            tables = load_calibration(args.model_params, args.controller_params)
            learning.pretrain(cfg["tracking"], tables, args.output / "tracking")
        learning.optimize(
            args.output / "tracking/best.npz", cfg["guidance"], args.output / "guidance"
        )
    elif args.action == "curves":
        from .curves import plot

        plot(args.run, args.output)
    elif args.action == "evaluate":
        from .evaluate import evaluate

        evaluate(args)
    else:
        from .video import record

        record(args)


if __name__ == "__main__":
    main()
