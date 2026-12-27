"""Invoke a pinned AVM-Twin script with its own argument parser and Isaac Sim lifecycle."""

import os
import runpy
import sys
from pathlib import Path


def main():
    import torch  # Load the Lab-distributed torch before optional Sim extension bundles.

    print("Torch", torch.__version__)
    mode, weights = sys.argv[1:3]
    del sys.argv[1:3]
    scripts = Path(os.environ["AVM_ROOT"]) / "scripts"
    programs = {
        "smoke": "smoke_drop",
        "camera": "smoke_camera",
        "movie": "render_clips",
        "benchmark": "exp3_landing_mc",
        "original": "run_mission",
        "evaluate": "run_mission",
        "gui": "run_mission",
    }
    name = sys.argv.pop(1).removesuffix(".py") if mode == "native" else programs[mode]
    if not name.isidentifier():
        raise ValueError("Expected a script name.")
    if mode == "movie":
        if (
            "--res" in sys.argv
            and sys.argv[sys.argv.index("--res") + 1] != "1920x1080"
            and "--flip" not in sys.argv
        ):
            if "--clips" not in sys.argv or {"all", "onboard"} & set(
                sys.argv[sys.argv.index("--clips") + 1].split(",")
            ):
                raise ValueError("Upstream onboard overlay requires 1920x1080.")
        if os.getenv("CF_MOVIE_WIND"):
            from avm import vehicle

            base = vehicle.AVM

            class Wind(base):
                def __init__(self, *args, **kw):
                    kw["wind_scale"] = float(os.environ["CF_MOVIE_WIND"])
                    super().__init__(*args, **kw)

            vehicle.AVM = Wind
    if mode == "gui":
        from avm import sim

        original = sim.launch

        def gui(*args, **kw):
            kw["headless"] = False
            return original(*args, **kw)

        sim.launch = gui
    if mode in {"movie", "evaluate", "benchmark", "gui"} and weights != "original":
        from avm import mission

        from experiment.filter import load, observer

        factor = float(os.getenv("CF_BANDWIDTH", "1.0"))
        if weights == "control":
            mission.Mission = observer(mission.Mission, bandwidth=factor)
        elif weights == "constant":
            mission.Mission = observer(mission.Mission, constant=0.35, bandwidth=factor)
        else:
            mission.Mission = observer(mission.Mission, weights=load(weights), bandwidth=factor)
    if "--out" not in sys.argv and mode in {"movie", "evaluate", "original", "benchmark", "gui"}:
        sys.argv += ["--out", mode + ("" if mode == "movie" else ".json")]
    if "--out" in sys.argv and mode in {"original", "evaluate", "gui"}:
        index = sys.argv.index("--out") + 1
        sys.argv[index] = os.path.abspath(sys.argv[index])
    runpy.run_path(str(scripts / (name + ".py")), run_name="__main__")


if __name__ == "__main__":
    main()
