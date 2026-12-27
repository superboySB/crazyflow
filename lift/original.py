"""Pass through to the pinned upstream TF Lite flight and native MuJoCo renderer."""

import sys

import numpy as np

from . import source


def compatible(make):
    """Convert only the input container, before MultiQuadEnv checks the 'random' sentinel."""

    def dispatch(*args, **kwargs):
        points = kwargs.get("trajectory")
        if isinstance(points, np.ndarray):
            kwargs["trajectory"] = points.tolist()
        return make(*args, **kwargs)

    return dispatch


def main():
    source.start()
    for i, arg in enumerate(sys.argv):
        if arg.startswith("--model-path="):
            sys.argv[i : i + 1] = ["--model-path", arg.split("=", 1)[1]]
            break
    if "--model-path" in sys.argv:
        i = sys.argv.index("--model-path") + 1
        if i < len(sys.argv):
            sys.argv[i] = str(source.resolve(sys.argv[i]))
    elif not set(sys.argv) & {"--help", "-h"}:
        import argparse

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--num-quads", "--num_quads", type=int, default=2)
        parser.add_argument("--config")
        args, _ = parser.parse_known_args()
        files = {
            1: "free" if args.config == "recovery-no-payload" else "single",
            2: "actor",
            3: "trio",
        }
        if args.num_quads not in files:
            parser.error("Pass --model-path for other aircraft counts")
        if "--num-quads" not in sys.argv and "--num_quads" not in sys.argv:
            sys.argv += ["--num-quads", str(args.num_quads)]
        path = source.ROOT / "release" / (files[args.num_quads] + ".tflite")
        print("Local training checkpoint:", path)
        sys.argv.extend(["--model-path", str(path)])
    from crazymarl.experiments import fly

    make = fly.jaxmarl.make
    fly.jaxmarl.make = compatible(make)
    try:
        fly.main()
    finally:
        fly.jaxmarl.make = make


if __name__ == "__main__":
    main()
