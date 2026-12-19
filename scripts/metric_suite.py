"""Run the matched single-view navigation study inside the data-volume containers."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Each name determines the weights and tracker. Historical groups retain their text preprocessing.
# Fields are upper checkpoint directory, local checkpoint family, mirror test, XY tracking.
TRIALS = {
    "old": ("waypoint", "foundation", False, False),
    "previous": ("vla/residual", "foundation", False, True),
    "legacy": ("waypoint", "jepa", False, False),
    "legacy-risk": ("waypoint", "risk-jepa", False, False),
    "prior": ("vla/residual", "jepa", False, True),
    "foundation": ("centered", "foundation", True, True),
    "centered": ("centered", "jepa", True, True),
    "center-risk": ("centered", "risk-jepa", True, True),
    "center-local-bc": ("centered", "risk-bc", True, True),
    "center-no-mirror": ("centered", "jepa", False, True),
    "direct": ("centered", "jepa", True, False),
    "bc": ("center-bc", "jepa", True, True),
    "center-bc-risk": ("center-bc", "risk-jepa", True, True),
    "recovery": ("centered", "escape-risk-jepa", True, True),
    "recovery-local-bc": ("centered", "escape-risk-bc", True, True),
    "recovery-upper-bc": ("center-bc", "escape-risk-jepa", True, True),
    "recovery-bc": ("center-bc", "escape-risk-bc", True, True),
    "bc-pair": ("center-bc", "risk-bc", True, True),
}

# The validation winner for each family is checked from selected.json at launch.
REPLAY = {
    "noise": ("recovery", "transition-recovery"),
    "noise-bc": ("recovery-bc", "supervised-recovery"),
    "noise-local": ("center-local-bc", "supervised-risk"),
    "release-local-risk": ("center-local-bc", "supervised-risk"),
    "release-bc-risk": ("bc-pair", "supervised-risk"),
    "release": ("recovery", "transition-recovery"),
    "release-risk": ("center-risk", "transition-risk"),
    "release-bc": ("recovery-bc", "supervised-recovery"),
    "release-cross": ("recovery-local-bc", "supervised-recovery"),
    "release-upper-bc": ("recovery-upper-bc", "transition-recovery"),
    "shuffle": ("recovery", "transition-recovery"),
}

TRAIN = {
    "single": [],
    "bearing": ["--compass"],
    "dual-free": ["--dual"],
    "dual": ["--dual", "--compass"],
    "center-free": ["--dual", "--centered"],
    "centered": ["--dual", "--compass", "--centered"],
    "center-bc": ["--dual", "--compass", "--centered", "--supervised-only"],
}


# Additional hypotheses. The previous metric study keeps its original group list.
# Each row fixes the source of the training snapshot, local weights and tracking mode.
UPDATES = {
    "guard": ("centered", "guard-jepa", "carry"),
    "safety": ("centered", "guard-margin-jepa", "carry"),
    "envelope": ("centered", "guard-margin-jepa", "sector"),
    "horizon": ("centered", "horizon-margin", "carry"),
    "sector": ("centered", "horizon-margin", "sector"),
    "sector-local": ("centered", "guard-margin-bc", "sector"),
    "sector-upper": ("center-bc", "horizon-margin", "sector"),
    "sector-bc": ("center-bc", "guard-margin-bc", "sector"),
    "sector-static": ("centered", "horizon-margin-static", "sector"),
    "sig-static": ("sig-center", "horizon-base-static", "sector"),
    "progress-static": ("centered", "horizon-base-static", "sector"),
    "progress-upper": ("center-bc", "horizon-base", "sector"),
    "progress": ("centered", "horizon-base", "sector"),
    "bypass": ("centered", "bypass-margin", "sector"),
    "lead": ("centered", "horizon-margin", "lead"),
    "lead-local": ("centered", "guard-margin-bc", "lead"),
    "lead-sig": ("sig-center", "guard-margin-bc", "lead"),
    "forecast": ("centered", "horizon-base", "forecast"),
    "forecast-zero": ("centered", "horizon-base", "forecast-zero"),
    "refit-one": ("refit/one", "horizon-base", "forecast"),
    "refit-recursive": ("refit/recursive", "horizon-base", "forecast"),
    "one-zero": ("refit/one", "horizon-base", "forecast-zero"),
    "recursive-zero": ("refit/recursive", "horizon-base", "forecast-zero"),
    "copy-static": ("centered", "horizon-base-static", "copy"),
    "copy-static-bc": ("center-bc", "horizon-base-static", "copy"),
    "copy-static-sig": ("sig-center", "horizon-base-static", "copy"),
    "copy-static-sig-bc": ("sig-bc", "horizon-base-static", "copy"),
    "sig-forecast": ("sig-center", "horizon-base", "forecast"),
    "sig-forecast-zero": ("sig-center", "horizon-base", "forecast-zero"),
    "sig-static-bc": ("sig-bc", "horizon-base-static", "sector"),
    "copy-bc": ("center-bc", "horizon-base", "copy"),
    "copy-sig": ("sig-center", "horizon-base", "copy"),
    "copy": ("centered", "horizon-base", "copy"),
    "gate": ("centered", "horizon-margin", "gate"),
    "range": ("centered", "horizon-margin", "range"),
    "close": ("centered", "horizon-margin", "close"),
    "flight": ("centered", "bypass-fit", "sector"),
    "flight-bc": ("centered", "bypass-fit-bc", "sector"),
    "sig-progress": ("sig-center", "horizon-base", "sector"),
    "sig-local": ("sig-center", "guard-margin-bc", "sector"),
    "sig": ("sig-center", "horizon-margin", "sector"),
    "sig-bc": ("sig-bc", "horizon-margin", "sector"),
    "relocalize": ("adapt/jepa", "horizon-margin", "sector"),
    "relocalize-bc": ("adapt/bc", "horizon-margin", "sector"),
    "relocalize-views": ("adapt/views", "horizon-margin", "sector"),
}
UPDATED_REPLAY = {
    "deploy-progress": "progress",
    "deploy-sig-progress": "sig-progress",
    "copy-export": "copy",
    "copy-static-export": "copy-static",
    "copy-static-sig-export": "copy-static-sig",
    "copy-static-sig-shuffle": "copy-static-sig",
    "noise-copy-static-sig": "copy-static-sig",
    "copy-static-shuffle": "copy-static",
    "noise-copy-static": "copy-static",
    "static-export": "progress-static",
    "sig-static-export": "sig-static",
    "local-export": "sector-local",
    "sig-local-export": "sig-local",
    "sector-export": "sector",
    "sector-shuffle": "sector",
    "sig-export": "sig",
    "sig-shuffle": "sig",
    "copy-shuffle": "copy",
    "progress-shuffle": "progress",
    "sig-static-shuffle": "sig-static",
    "noise-copy": "copy",
    "noise-progress": "progress",
    "noise-sig-static": "sig-static",
}

UPDATED_TRAIN = {
    "column": ["--columns", "--epochs", 10, "--dropout", 0.20],
    "column-bc": ["--columns", "--epochs", 10, "--dropout", 0.20, "--supervised-only"],
    "sig-center": [],
    "sig-bc": ["--supervised-only"],
}


def upper_folder(root, model):
    return root / model if model.startswith(("adapt/", "refit/")) else root / "upper" / model


def updated_paths(root, trial):
    model, controller, _ = UPDATES[trial]
    return upper_folder(root, model), root / "tof2" / controller / "best.pt"


def folders(runs, trial):
    model, tof, _, _ = TRIALS[trial]
    root = runs / "dec20"
    top = runs / model if model in {"waypoint", "vla/residual"} else root / "upper" / model
    bottom = runs / "vla/tof" if tof == "foundation" else root / "tof" / tof
    folder = {"old": runs / "vla/legacy", "previous": runs / "vla/combined"}.get(
        trial, root / trial
    )
    return top, bottom / "best.pt", folder


def deployment(root, trial):
    weights = Path(__file__).resolve().parents[1] / "assets"
    if trial in UPDATED_REPLAY:
        model = UPDATES[UPDATED_REPLAY[trial]][0]
        controller = UPDATES[UPDATED_REPLAY[trial]][1]
        asset = {
            "horizon-base-static": "transition-progress-static",
            "horizon-base": "transition-progress",
            "guard-margin-bc": "supervised-guard",
            "horizon-margin": "transition-guard",
        }[controller]
        top = weights / ("metric-siglip" if model == "sig-center" else "metric")
    else:
        baseline, asset = REPLAY[trial]
        model = TRIALS[baseline][0]
        top = weights / "metric" if model == "centered" else root / "bcdeploy"
    bottom = weights / "tof" / (asset + ".pt")
    choices = [json.loads((top / f"wp-{i}" / "selected.json").read_bytes()) for i in range(3)]
    seed = min(choices, key=lambda e: e["val_selection_m"])["seed"]
    policies = [] if trial in {"release-cross", "release-upper-bc"} else [seed]
    return top, bottom, policies + [3]


def commands(args):
    nav = args.root
    runs = nav / "runs"
    root = runs / "dec20"
    source = nav / "refs/ScaleNav"
    common = ["--source", source]
    data = nav / "data"
    models = nav / "models"
    if args.stage == "cache":
        yield [
            "full_features",
            "--root",
            data,
            *common,
            "--models",
            models,
            "--stream",
            "simulation",
            "--mirror",
            "--batch",
            256,
            "--workers",
            12,
        ]
        for is_test in (False, True):
            yield [
                "cache_reflected_text",
                *common,
                "--wan",
                models / "Wan2.2-TI2V-5B",
                "--output",
                root / ("reflected-eval.pt" if is_test else "reflected.pt"),
                *(["--benchmark"] if is_test else []),
            ]
        return
    if args.stage == "train":
        if args.trial in UPDATED_TRAIN:
            extra = [*TRAIN["centered"], *UPDATED_TRAIN[args.trial]]
            if args.trial.startswith("sig-"):
                extra.extend(["--siglip-text", root / "poses/train-siglip.pt"])
        else:
            extra = TRAIN[args.trial]
        legacy_text = (
            []
            if args.trial.startswith("sig-")
            else [
                "--pretrained",
                runs / "full",
                "--text",
                runs / "vla/text",
                "--reflected",
                root / "reflected.pt",
            ]
        )
        yield [
            "train_metric",
            "--root",
            data / "full",
            *common,
            *legacy_text,
            "--output",
            root / "upper" / args.trial,
            "--seeds",
            *args.seeds,
            *extra,
        ]
        return
    if args.stage == "summary":
        yield ["summarize_metric", *common, "--runs", runs, "--output", args.output]
        return
    if args.stage == "export":
        yield [
            "export_metric",
            "--checkpoints",
            root / "upper" / args.trial,
            "--output",
            args.output,
            "--all",
        ]
        return
    replay = args.trial in REPLAY or args.trial in UPDATED_REPLAY
    tracker = "carry"
    if args.trial in UPDATED_REPLAY:
        model, controller, tracker = UPDATES[UPDATED_REPLAY[args.trial]]
        top, bottom, ids = deployment(root, args.trial)
        folder = root / args.trial
        carry = mirror = True
    elif args.trial in UPDATES:
        model, controller, tracker = UPDATES[args.trial]
        top, bottom = updated_paths(root, args.trial)
        folder = root / args.trial
        ids = list(range(3))
        carry = mirror = True
    elif replay:
        model, controller, mirror, carry = TRIALS[REPLAY[args.trial][0]]
        top, bottom, ids = deployment(root, args.trial)
        folder = root / args.trial
    else:
        model, controller, mirror, carry = TRIALS[args.trial]
        top, bottom, folder = folders(runs, args.trial)
        ids = list(range(3))
    binding = ["--checkpoints", top, "--tof-checkpoint", bottom]
    if args.stage == "serve":
        service = ["--models", models, *binding, "--port", args.port, "--cuda-graph"]
        if model in ("waypoint", "vla/residual"):
            mode = ["--text", runs / "vla/text", "--carry-waypoint"] if model != "waypoint" else []
            yield [
                "serve_waypoint",
                "--root",
                data / "full",
                "--modes",
                "net",
                "--tof-transition",
                *mode,
                *service,
            ]
        else:
            text = runs / "vla/text/benchmark-umt5.pt"
            reflected = root / "reflected-eval.pt"
            if model.startswith("sig-"):
                text = reflected = root / "poses/eval-siglip.pt"
            options = ["--mirrored", reflected] if mirror else []
            if tracker != "carry":
                options.extend(["--tracker", tracker])
            if replay:
                options.extend(["--seeds", *ids[:-1], "--ensemble"])
                if args.trial == "shuffle" or args.trial.endswith("-shuffle"):
                    options.append("--shuffle")
            if not carry:
                options.append("--direct")
            yield [
                "serve_metric",
                "--text",
                text,
                "--controller",
                "foundation" if controller == "foundation" else "transition",
                *options,
                *service,
            ]
        return
    out = folder / "eval"
    shared = [*common, "--data", data / "interior", "--output", out]
    sim = ["evaluate_waypoint", *shared, "--shards", 8, *binding]
    if args.trial.startswith("noise"):
        sim.append("--sensor-noise")
    if args.stage == "merge":
        yield [*sim, "--merge"]
        yield ["image_goal_reach", *shared, "--results", out / "episode_results.jsonl"]
    else:
        policies = []
        for offset, k in enumerate(ids):
            policies.extend(["--policy", f"wp-net-{k}=http://127.0.0.1:{args.port + offset}"])
        for i in range(8) if args.shard is None else [args.shard]:
            yield [
                *sim,
                "--shard",
                i,
                "--videos",
                2,
                "--mode",
                "dynamics",
                "--max-steps",
                100,
                "--stop-confirmations",
                2,
                "--stop-threshold",
                0.5,
                *policies,
            ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["cache", "train", "serve", "eval", "merge", "summary", "export"]
    )
    p.add_argument("trial", nargs="?", default="centered")
    p.add_argument("--root", type=Path, default=Path("/nav"))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--shard", type=int, choices=range(8))
    p.add_argument("--port", type=int, default=20120)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.stage == "train" and args.trial not in TRAIN.keys() | UPDATED_TRAIN.keys():
        p.error(f"Expected a training variant in {list(TRAIN | UPDATED_TRAIN)}")
    if args.stage in {"serve", "eval", "merge"} and args.trial not in (
        TRIALS.keys() | REPLAY.keys() | UPDATES.keys() | UPDATED_REPLAY.keys()
    ) - {
        "old",
        "previous",
    }:
        p.error("Choose a new trial from TRIALS. Historical trials reuse their saved rollouts.")
    if args.stage == "export" and args.trial not in {"centered", "center-bc"}:
        p.error("Export expects centered or center-bc")
    if args.stage == "export" and args.output is None and args.trial == "center-bc":
        args.output = args.root / "runs/dec20/bcdeploy"
    if args.output is None:
        args.output = Path("assets/metric" if args.stage == "export" else "reports")
    here = Path(__file__).resolve().parents[1]
    refs = args.root / "refs"
    os.environ["PYTHONPATH"] = os.pathsep.join(
        map(
            str,
            [
                here,
                refs,
                refs / "ScaleNav/src",
                refs / "open_solved_jepa/src",
                refs / "SADL/src/model",
                os.environ.get("PYTHONPATH", ""),
            ],
        )
    )
    for name, *params in commands(args):
        subprocess.run(
            [sys.executable, "-u", here / "scripts" / f"{name}.py", *map(str, params)], check=True
        )
