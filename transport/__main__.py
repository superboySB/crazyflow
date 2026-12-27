"""Docker entry points."""

import argparse
from pathlib import Path

import yaml

from . import runtime as rt


def parse():
    p = argparse.ArgumentParser(
        description="Planar cooperative transport with the published DGPPO model."
    )
    choices = p.add_subparsers(dest="command", required=True)
    train = choices.add_parser(
        "train", help="Optimize an official DGPPO policy and two critics."
    )
    train.add_argument("--config", type=Path, default=Path("config/focus.yaml"))
    train.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/primary"),
        help="New directory for the training group.",
    )
    for key in ("updates", "worlds", "minibatch", "validation", "check_every"):
        train.add_argument("--" + key.replace("_", "-"), type=int)
    select = choices.add_parser(
        "select", help="Choose among the three 60-update pilots."
    )
    select.add_argument("--root", type=Path, default=Path("release/tuning"))
    select.add_argument("--output", type=Path, default=Path("outputs/tuning"))
    protect = choices.add_parser(
        "guard", help="Tune optional graph feedback on new validation episodes."
    )
    protect.add_argument("--output", type=Path, default=Path("outputs/tuning"))
    contact = choices.add_parser(
        "contact", help="Replay the published LiDAR near-miss example."
    )
    contact.add_argument("--output", type=Path, default=Path("outputs/contact"))
    evaluate = choices.add_parser(
        "evaluate", help="Compare controllers on matched held-out worlds."
    )
    evaluate.add_argument(
        "--groups", nargs="+", default=["official", "primary", "wide"]
    )
    evaluate.add_argument(
        "--scenarios", nargs="+", choices=rt.SPECS, default=list(rt.SPECS)
    )
    evaluate.add_argument(
        "--feedback",
        choices=["main", "raw", "guard"],
        default="main",
        help="For the extra study, raw and guard use a second independent test split.",
    )
    evaluate.add_argument("--count", type=int, default=1000)
    evaluate.add_argument("--parallel", type=int, default=100)
    evaluate.add_argument("--output", type=Path, default=Path("outputs/report"))
    for cmd in train, evaluate:
        cmd.add_argument("--seeds", type=int, nargs="+", default=[31, 73, 211])
    bench = choices.add_parser(
        "benchmark", help="Measure full deterministic rollouts without optimization."
    )
    bench.add_argument(
        "--sizes", type=int, nargs="+", default=[32, 128, 256, 512, 1024, 2048, 4096]
    )
    bench.add_argument("--output", type=Path, default=Path("outputs/report"))
    video = choices.add_parser(
        "video", help="Render the original Matplotlib replay and paired videos."
    )
    video.add_argument("--manifest", type=Path, default=Path("config/videos.yaml"))
    video.add_argument("--output", type=Path, default=Path("outputs/movies"))
    video.add_argument("--group", default="primary")
    video.add_argument("--seed", type=int, default=31)
    video.add_argument("--cases", nargs="+")
    figures = choices.add_parser(
        "figures", help="Plot the training and evaluation reports."
    )
    figures.add_argument("--output", type=Path, default=Path("outputs/plots"))
    for cmd in evaluate, video, figures:
        cmd.add_argument(
            "--root",
            type=Path,
            default=Path("release"),
            help="Directory containing the training groups.",
        )
    return p.parse_args()


def main():
    args = parse()
    rt.verify()
    if args.command == "train":
        from .learn import run

        cfg = yaml.safe_load(args.config.read_text())
        cfg.update({k: v for k, v in vars(args).items() if k in cfg and v is not None})
        for seed in args.seeds:
            run(args.root / str(seed), cfg, seed)
    elif args.command == "select":
        from .select import select

        select(args)
    elif args.command == "guard":
        from .guard import tune

        tune(args)
    elif args.command == "contact":
        from .contact import contact

        contact(args)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args)
    elif args.command == "benchmark":
        from .bench import benchmark

        benchmark(args)
    elif args.command == "video":
        from .video import video

        video(args)
    elif args.command == "figures":
        from .figures import figures

        figures(args)


if __name__ == "__main__":
    main()
