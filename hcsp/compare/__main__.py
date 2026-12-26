from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description="HCSP 接传攻多智能体对照。完整步骤见 docs/comparison.md")
    parser.add_argument(
        "command",
        choices=[
            "mappo",
            "ma",
            "wm",
            "test",
            "limited",
            "test-limited",
            "test-clock",
            "movies",
            "report",
        ],
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--seed", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--validate", type=int, default=256)
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--ppo-lr", type=float, default=0.001)
    parser.add_argument("--ma-lr", type=float, default=0.002)
    parser.add_argument("--collect", type=int, default=32)
    parser.add_argument("--fit-steps", type=int, default=4096)
    parser.add_argument(
        "--source",
        type=Path,
        help="test a release or a completed training directory, defaults to --output",
    )
    parser.add_argument("--episodes", type=int, default=512)
    args = parser.parse_args()
    if args.command in ("ma", "mappo", "wm", "limited"):
        if not (2 <= args.collect < args.steps):
            parser.error("require 2 <= collect < steps")
        if min(args.fit_steps, args.interval, args.batch, args.validate, args.epochs) <= 0:
            parser.error("training lengths must be positive")
    elif args.episodes <= 0:
        parser.error("episodes must be positive")
    if args.command in ("mappo", "limited"):
        if args.command == "limited":
            # Same true-Crazyflow acquisition and same number of validation checkpoints.
            if args.steps % args.interval or args.collect % (args.steps // args.interval):
                parser.error("limited requires an equal integer validation interval")
            args.interval = args.collect // (args.steps // args.interval)
            args.steps = args.collect
        from .runner import mappo

        for seed in args.seed:
            mappo(args, seed)
    elif args.command == "ma":
        from .world import ma

        for seed in args.seed:
            ma(args, seed)
    elif args.command == "wm":
        from .world import mappo_wm

        for seed in args.seed:
            mappo_wm(args, seed)
    elif args.command == "movies":
        from .movies import run

        run(args)
    elif args.command == "report":
        from .report import run

        run(args)
    elif args.command == "test-clock":
        from .results import common_clock

        common_clock(args)
    elif args.command == "test-limited":
        from .results import limited

        limited(args)
    else:
        from .results import run

        run(args)


if __name__ == "__main__":
    main()
