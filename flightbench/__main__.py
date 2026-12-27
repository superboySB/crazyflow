"""Run a benchmark command without importing unrelated graphics or JAX components."""

import argparse
import importlib
import sys

p = argparse.ArgumentParser(prog="./dani")
p.add_argument(
    "command",
    choices=(
        "maps",
        "train",
        "evaluate",
        "play",
        "curves",
        "distill",
        "difficulty",
        "scale",
        "stress",
        "shifts",
        "delay",
        "explore",
        "parity",
        "recheck",
    ),
)
args = p.parse_args(sys.argv[1:2])
importlib.import_module("flightbench." + args.command).main(sys.argv[2:])
