"""Docker front end for SingleJuggle."""

from argparse import ArgumentParser

from .task import SUITES


def positive(s):
    n = int(s)
    if n <= 0:
        raise ValueError("expected a positive integer")
    return n


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--seed", type=int, default=2)
    train.add_argument("--iterations", type=positive, default=5000)
    train.add_argument("--batch-size", type=positive, default=1024)
    train.add_argument("--lr", type=float, default=0.0025)
    train.add_argument("--validate-every", type=positive, default=100)
    train.add_argument("--validation-size", type=positive, default=512)
    train.add_argument("--model-params", default="config/vehicle.toml")
    train.add_argument("--controller-params", default="config/controller.toml")
    train.add_argument("--out", default="outputs/train")
    tune = commands.add_parser("tune")
    tune.add_argument("--weights", default="outputs/train/best.npz")
    tune.add_argument("--out", default="outputs/tune")
    tune.add_argument("--iterations", type=positive, default=50)
    tune.add_argument("--pairs", type=positive, default=12)
    tune.add_argument("--episodes", type=positive, default=48)
    tune.add_argument("--validation-size", type=positive, default=512)
    tune.add_argument("--seed", type=int, default=555)
    tune.add_argument("--sigma", type=float, default=0.02)
    curves = commands.add_parser("curves")
    curves.add_argument("--run", default="release")
    curves.add_argument("--tune-run", default="release/tune")
    curves.add_argument("--out", default="outputs/learning.svg")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--episodes", type=positive, default=1024)
    evaluate.add_argument("--suite", choices=[*SUITES, "all"], default="all")
    evaluate.add_argument("--sweep", action="store_true")
    play = commands.add_parser("play")
    play.add_argument("--suite", choices=[*SUITES, "all"], default="all")
    evaluate.add_argument("--episode", type=int, default=0, help="zero-based trace index to save")
    play.add_argument("--from-run", default="outputs/evaluation")
    play.add_argument("--preview", action="store_true")
    evaluate.add_argument("--weights", default="release/tune/best.npz")
    evaluate.add_argument("--seed", type=int, default=271828)
    evaluate.add_argument("--out", default="outputs/evaluation")
    play.add_argument("--out", default="outputs/videos")
    args = parser.parse_args()
    if args.command == "train":
        from .train import train

        train(args)
    elif args.command == "evaluate":
        from .evaluate import evaluate

        evaluate(args)
    elif args.command == "tune":
        from .tune import tune

        tune(args)
    elif args.command == "curves":
        from .curves import curves

        curves(args)
    else:
        from .movie import play

        play(args)


if __name__ == "__main__":
    main()
