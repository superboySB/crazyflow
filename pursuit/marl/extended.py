"""Run or audit the longer four-way experiment without changing the original release."""

import argparse
from pathlib import Path

import yaml

METHODS = ("mappo", "direct", "supermimic", "mabptt")
LABELS = ("MAPPO", "Physics BPTT", "Online BPTT", "MA-BPTT")
COLORS = ("#BB5933", "#3A65A8", "#8B50A1", "#087B74")
BUDGETS = ("full", "all_steps", "clock", "half")
SUITES = ("stress", "rotated", "grid", "mixed")
TEST_KEY = 868223
N = 256


def scenes(name):
    import jax

    from pursuit import evaluate, task

    if name != "mixed":
        return evaluate.conditions(name, TEST_KEY, N)
    key = jax.random.fold_in(jax.random.key(TEST_KEY), 10)
    a, b = jax.random.split(key)
    return task.random_cylinders(b, task.scenes(a, N, 1.75, rotate=True))


def main():
    parser = argparse.ArgumentParser(
        prog="./dani long",
        description="Paired long runs for four guidance methods on the same physical pursuit task.",
    )
    trainers = (*METHODS, "mabptt-value")
    parser.add_argument(
        "stage", choices=[*trainers, "evaluate-value", "evaluate", "diagnostics", "curves", "video"]
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/long"),
        help="Training directory or release/extended",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/extended-report"))
    parser.add_argument(
        "--world",
        type=Path,
        default=Path("release/marl/world"),
        help="MA-BPTT world used for the frozen-model methods and diagnostics",
    )
    parser.add_argument("--config", type=Path, default=Path("config/extended.yaml"))
    parser.add_argument("--seeds", nargs="+", type=int, help="Select seeds for a training command")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.seeds and (args.stage not in trainers or not set(args.seeds) <= set(cfg["seeds"])):
        parser.error("--seeds selects configured training seeds")
    if args.stage in trainers:
        from .common import H
        from .train import train

        if cfg["online"]["warmup"] >= cfg["updates"] or not 1 <= cfg["online"]["horizon"] <= H:
            parser.error("Invalid warmup or window length")
        if H % cfg["mabptt"]["horizon"] or H * cfg["batch"] % cfg["mappo"]["minibatches"]:
            parser.error("Use whole MA-BPTT windows and PPO minibatches")
        train(args, cfg)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.stage == "evaluate":
            from .paired import evaluate

            evaluate(args, cfg)
        elif args.stage == "evaluate-value":
            from .bootstrap import evaluate

            evaluate(args, cfg)
        elif args.stage == "diagnostics":
            from .sensitivity import diagnose

            diagnose(args, cfg)
        elif args.stage == "curves":
            from .plots import draw

            draw(args, cfg)
        else:
            from .multiview import record

            record(args, cfg)


if __name__ == "__main__":
    main()
