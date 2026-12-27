from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(
        description="HCSP 四方实验见 docs/bptt.md，首轮对照见 docs/comparison.md。",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "command",
        choices=[
            "mappo",
            "ma",
            "wm",
            "physical",
            "frozen",
            "test-frozen",
            "gradcheck",
            "study",
            "audit",
            "film",
            "overview",
            "mimic",
            "cut",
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
    parser.add_argument("--batch", type=int, default=256, help="每批真实与想象球权总数")
    parser.add_argument("--validate", type=int, default=256)
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--ppo-lr", type=float, default=0.001)
    parser.add_argument("--ma-lr", type=float, default=0.002)
    parser.add_argument(
        "--collect", type=int, default=32, help="MA-BPTT 采集批数或 SuperMimic 预热批数"
    )
    parser.add_argument("--fit-steps", type=int, default=4096)
    parser.add_argument(
        "--source",
        type=Path,
        help="study 和 overview 指向含 team 与 extended 的根目录。首轮 test 可以省略",
    )
    parser.add_argument("--episodes", type=int, default=512)
    parser.add_argument(
        "--model-updates", type=int, default=8, help="在线模型每批拟合次数，预热期间乘以 4"
    )
    parser.add_argument("--clip", choices=["serve", "gust", "contrast"])
    args = parser.parse_args()
    if args.command != "film":
        del args.clip
    if args.command not in ("mimic", "cut"):
        del args.model_updates
    elif args.batch % 2 or args.model_updates < 1:
        parser.error("mimic requires an even batch size and at least one model update")
    if args.command in ("ma", "mappo", "wm", "limited", "physical", "mimic", "cut", "frozen"):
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
    elif args.command == "film":
        from .film import run

        run(args)
    elif args.command == "overview":
        from .overview import run

        run(args)
    elif args.command == "audit":
        from .study import audit

        audit(args)
    elif args.command == "study":
        from .study import run

        run(args)
    elif args.command == "gradcheck":
        from .gradcheck import run

        run(args)
    elif args.command == "frozen":
        from .frozen import train_frozen

        for seed in args.seed:
            train_frozen(args, seed)
    elif args.command == "test-frozen":
        from .frozen import evaluate

        evaluate(args)
    elif args.command == "physical":
        from .physical import physical

        for seed in args.seed:
            physical(args, seed)
    elif args.command in ("mimic", "cut"):
        from .mimic import mimic

        for seed in args.seed:
            mimic(args, seed)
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
