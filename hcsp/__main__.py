from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--iterations", type=int, default=6000)
    t.add_argument("--validate", type=int, default=50)
    t.add_argument("--batch", type=int, default=1024)
    t.add_argument("--seed", type=int, default=424)
    t.add_argument("--lr", type=float, default=0.0015)
    t.add_argument("--output", type=Path, default=Path("outputs/train"))
    t.add_argument("--model-params", type=Path, default=Path("config/vehicle.toml"))
    t.add_argument("--controller-params", type=Path, default=Path("config/controller.toml"))
    s = sub.add_parser("solve")
    s.add_argument("--run", type=Path, default=Path("outputs/train"))
    s.add_argument("--seed", type=int, default=8004)
    s.add_argument("--pairs", type=int, default=128)
    e = sub.add_parser("evaluate")
    e.add_argument("--run", type=Path, default=Path("release"))
    e.add_argument("--seed", type=int, default=91917)
    e.add_argument("--episodes", type=int, default=256)
    e.add_argument("--output", type=Path, default=Path("outputs/eval"))
    r = sub.add_parser("record")
    r.add_argument("--input", type=Path, default=Path("outputs/eval"))
    r.add_argument("--output", type=Path, default=Path("outputs/movies"))
    r.add_argument("--case", choices=("central", "diagonal", "duel", "gust"))
    c = sub.add_parser("plot")
    c.add_argument("--run", type=Path, default=Path("release"))
    c.add_argument("--output", type=Path, default=Path("outputs/training.png"))
    args = parser.parse_args()
    for name in ("iterations", "batch", "validate", "pairs", "episodes", "lr"):
        if getattr(args, name, 1) <= 0:
            parser.error(f"--{name} must be positive")
    if args.command == "train":
        from .plant import load_vehicle
        from .train import train

        train(load_vehicle(args.model_params, args.controller_params), args)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args)
    elif args.command == "plot":
        from .plot import plot

        plot(args)
    elif args.command == "record":
        from .movie import record

        record(args)
    elif args.command == "solve":
        from .league import solve

        solve(args)


if __name__ == "__main__":
    main()
