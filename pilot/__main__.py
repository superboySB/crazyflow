from argparse import ArgumentParser

from . import task


def main():
    cli = ArgumentParser(description=task.TITLE + " | Crazyflow")
    cmd = cli.add_subparsers(dest="verb", required=True)
    train = cmd.add_parser("train")
    train.add_argument("--method", choices=task.METHODS, default="bptt")
    train.add_argument("--level", choices=task.LEVELS, default=task.TRAIN)
    train.add_argument(
        "--aim", type=float, default=0.0, help="additional tracking weight for PPO reward shaping"
    )
    train.add_argument(
        "--lag-ms", type=int, default=None, help="override maximum training latency, in ms"
    )
    train.add_argument("--envs", type=int, default=8192)
    train.add_argument(
        "--steps", type=int, default=1024, help="updates, 50 control ticks per update"
    )
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--lr", type=float, default=None)
    train.add_argument("--check", type=int, default=64)
    train.add_argument("--init", help="optional actor for fine tuning")
    train.add_argument("--out", default="outputs/model")
    test = cmd.add_parser("evaluate")
    test.add_argument("actors", nargs="+")
    test.add_argument(
        "--isolate",
        action="store_true",
        help="also test initial tilt, vehicle, wind and latency separately",
    )
    test.add_argument(
        "--latency",
        action="store_true",
        help="fixed 0 to 160 ms delay sweep with stress disturbances",
    )
    test.add_argument("--envs", type=int, default=256)
    test.add_argument("--seed", type=int, default=86214)
    test.add_argument("--out", default="outputs/test")
    for p in (train, test):
        p.add_argument("--model-params", default="config/vehicle.toml")
        p.add_argument("--controller-params", default="config/controller.toml")
    args = cli.parse_args()
    if args.verb == "train":
        from .train import run
    else:
        from .evaluate import run
    run(args)


if __name__ == "__main__":
    main()
