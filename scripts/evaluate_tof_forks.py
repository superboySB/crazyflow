"""Lock equal-budget training and paired control settings before independent flights."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import torch

from scale_nav.tof_guard import FORMAT, GuardNet
from scripts.check_tof_rooms import run

DEV_SEED = 20390122
TEST_SEED = 20400122
DEV_PAIRS = 64
TEST_PAIRS = 48
MODES = ("bc", "jepa")
# Same 16 settings for both arms. Horizon weights are fixed before seeing development results.
GRID = list(itertools.product((0.0, 0.5), (24.0, 48.0), (0.0, 0.20), (0.20, 0.65)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def state(args, key, choice, ablation=""):
    folder = "base-" + key if ablation == "base" else "fit-" + key
    path = args.root / folder / ("best.pt" if ablation == "base" else "terminal.pt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["config"]["supervised"] != (key == "bc"):
        raise ValueError("Training arm mismatch")
    mirror, risk, slowdown, factor = GRID[choice]
    saved.update(
        format=FORMAT,
        settings=[mirror, risk, 5.0, 1.5, slowdown, 0.0, 0.0],
        bypass=[0.0, factor, 0.0, 1.0],
    )
    if key == "jepa" and ablation != "static":
        saved["horizon"] = [0.0, 12.0]
        if ablation == "no-action":
            # Keep previous motion and the candidate-specific tracking context intact.
            saved["model"]["forward_head.0.weight"][:, 96:99].zero_()
        if ablation == "copy":
            for p in ("weight", "bias"):
                saved["model"]["forward_head.3." + p].zero_()
    GuardNet().load_checkpoint(saved)
    return saved


def develop(args):
    if (args.root / "freeze.json").exists():
        raise ValueError("Use a fresh root for a new experiment")
    out = args.root / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    args.policies = []
    manifest = json.loads((args.rooms / "manifest.json").read_text())
    configs = []
    for key in MODES:
        for i in range(len(GRID)):
            name = f"{key}-{i}"
            path = out / f"{name}.pt"
            saved = state(args, key, i)
            if i == 0:
                cfg = dict(saved["config"])
                cfg.pop("supervised")
                fit = dict(saved["fork_training"])
                fit.pop("initial_sha256")
                configs.append((cfg, fit, saved["step"]))
                if (
                    cfg["dev"]["names"] != manifest["dev"]
                    or cfg["train"]["names"] != manifest["train"]
                ):
                    raise ValueError("Unknown development rooms")
            torch.save(saved, path)
            args.policies.append(f"{name}={path}")
    if configs[0] != configs[1]:
        raise ValueError("Use matched base and adaptation budgets")
    args.dev = True
    args.resample, args.pairs = DEV_SEED, DEV_PAIRS
    args.output = args.root / "development"
    run(args)
    summary = json.loads((args.output / "summary.json").read_text())

    def score(key, i):
        values = summary["trials"][f"{key}-{i}"]["all"]
        return values["reached"] - 0.6 * values["collisions"]

    shared = max(range(len(GRID)), key=lambda i: sum(score(k, i) for k in MODES))
    own = {k: max(range(len(GRID)), key=lambda i: score(k, i)) for k in MODES}
    assets = args.root / "frozen"
    assets.mkdir(parents=True, exist_ok=True)
    files = {}
    for key in MODES:
        for version, choice in [("", shared), ("best", own[key]), ("base", shared)]:
            name = key if not version else f"{key}-{version}"
            path = assets / f"{name}.pt"
            if version == "base":
                torch.save(state(args, key, choice, version), path)
            else:
                path.write_bytes((out / f"{key}-{choice}.pt").read_bytes())
            files[name] = digest(path)
    for ablation in ("static", "no-action", "copy"):
        path = assets / f"jepa-{ablation}.pt"
        torch.save(state(args, "jepa", shared, ablation), path)
        files[f"jepa-{ablation}"] = digest(path)
    for key, filename in [("prior-bc", "supervised"), ("prior-jepa", "transition")]:
        path = assets / f"{key}.pt"
        path.write_bytes(Path(f"assets/tof/{filename}-flight-bypass.pt").read_bytes())
        files[key] = digest(path)
    lock = {
        "grid": GRID,
        "shared": shared,
        "own": own,
        "hashes": files,
        "base": configs[0][0],
        "fit": configs[0][1],
        "test_seed": TEST_SEED,
        "pairs": TEST_PAIRS,
        "dev": summary,
        "training": {
            k: json.loads((args.root / ("fit-" + k) / "results.json").read_text()) for k in MODES
        },
    }
    write(args.root / "freeze.json", lock)
    print("shared", shared, "individual", own, "hashes", files, flush=True)


def evaluate(args):
    freeze = json.loads((args.root / "freeze.json").read_text())
    names = json.loads((args.rooms / "manifest.json").read_text())["names"]
    cfg = freeze["base"]
    if len(names) != 45 or set(names) & set(cfg["train"]["names"] + cfg["dev"]["names"]):
        raise ValueError("Held-out mesh overlap")
    args.policies = []
    for key, expected in freeze["hashes"].items():
        path = args.root / "frozen" / f"{key}.pt"
        if digest(path) != expected:
            raise ValueError("Changed checkpoint after freezing")
        args.policies.append(f"{key}={path}")
    args.dev = False
    args.resample, args.pairs = freeze["test_seed"], freeze["pairs"]
    args.output = args.root / "secondary"
    run(args)


def replicate(args):
    primary = json.loads((args.root / "freeze.json").read_text())
    args.root = args.root / "repeat"
    if (args.root / "freeze.json").exists():
        raise ValueError("The repeat is already frozen")
    assets = args.root / "frozen"
    assets.mkdir(parents=True, exist_ok=True)
    lock = {
        "shared": primary["shared"],
        "base": dict(primary["base"], seed=2617),
        "fit": primary["fit"],
        "test_seed": primary["test_seed"],
        "pairs": primary["pairs"],
        "training": {},
        "hashes": {},
    }
    for key in MODES:
        model = state(args, key, lock["shared"])
        fit = dict(model["fork_training"])
        fit.pop("initial_sha256")
        if model["config"] != dict(lock["base"], supervised=key == "bc") or fit != lock["fit"]:
            raise ValueError("Repeated seed or training budget mismatch")
        lock["training"][key] = json.loads(
            (args.root / ("fit-" + key) / "results.json").read_text()
        )
        for item in (
            ["bc"] if key == "bc" else ["jepa", "jepa-static", "jepa-no-action", "jepa-copy"]
        ):
            path = assets / f"{item}.pt"
            torch.save(state(args, key, lock["shared"], item.partition("-")[2]), path)
            lock["hashes"][item] = digest(path)
    write(args.root / "freeze.json", lock)
    evaluate(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "rooms", "meshes", "socket"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("stage", choices=("develop", "evaluate", "replicate"))
    opts = parser.parse_args()
    if opts.stage == "develop":
        develop(opts)
    elif opts.stage == "replicate":
        replicate(opts)
    else:
        evaluate(opts)
