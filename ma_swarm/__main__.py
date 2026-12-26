"""Command-line entry for training and evaluating the four-agent swap task."""

from argparse import ArgumentParser
from pathlib import Path

METHODS = ("mappo", "mabptt", "mappo_wm")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "train", "evaluate", "time-trial", "wm-trial"])
    parser.add_argument("--out", type=Path, default=Path("outputs/ma"))
    parser.add_argument("--method", choices=[*METHODS, "all"], default="all")
    parser.add_argument("--release", type=Path, default=Path("docs/ma_swarm/release"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage == "fit":
        from .model import fit

        opt = dict(n=128, steps=20) if args.smoke else {}
        fit(args.out / "model", **opt)
    elif args.stage == "time-trial":
        from .train import train

        train(args.out, args.out / "model", "mabptt_time", steps=26000, interval=1300)
    elif args.stage == "wm-trial":
        from .train import train

        train(args.out, args.out / "model", "mappo_wm_long", steps=26000, interval=1300)
    elif args.stage == "train":
        from .train import train

        opt = dict(steps=3, batch=8, valid=8, interval=1, seeds=(19, 23)) if args.smoke else {}
        for name in METHODS if args.method == "all" else [args.method]:
            train(args.out, args.out / "model", name, **opt)
    else:
        from .evaluate import evaluate

        evaluate(args.release, args.out, smoke=args.smoke)


if __name__ == "__main__":
    main()
