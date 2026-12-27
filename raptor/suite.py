"""Reconstruct the training suite, validate records and select using validation only."""

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SEEDS = (17, 43, 89)
SCHEDULE = {
    # parallel worlds, updates, Adam learning rate, training conditions, initialization, imitation updates
    "compact": (2048, 16384, 0.0002, "mixed", "official", 0),
    "main": (8192, 4096, 0.0002, "mixed", "official", 0),
    "wide": (32768, 1024, 0.0002, "mixed", "official", 0),
    "large": (32768, 4096, 0.0002, "mixed", "official", 0),
    "plain": (8192, 4096, 0.0002, "nominal", "official", 0),
    "long": (8192, 16384, 0.00015, "mixed", "official", 0),
    "fresh": (4096, 8192, 0.0004, "mixed", "scratch", 4096),
    "random": (4096, 16384, 0.0008, "mixed", "scratch", 0),
    "rate": (2048, 4096, 0.00018, "rate", "random", 0),
    "lag": (4096, 8192, 0.00015, "lag", "main", 0),
}
FAMILIES = {
    "finetune": ("compact", "main", "wide", "plain", "long", "large"),
    "fresh": ("fresh",),
    "random": ("random",),
    "lag": ("lag",),
    "rate": ("rate",),
}


def config(label, base):
    recipe, seed = label.split("-")
    if int(seed) not in SEEDS:
        raise ValueError(label)
    envs, steps, lr, regime, init, imitate = SCHEDULE[recipe]
    if init in ("main", "random"):
        init = str(base / f"{init}-{seed}" / "best.npz")
    return dict(
        out=str(base / label),
        seed=int(seed),
        envs=envs,
        steps=steps,
        lr=lr,
        regime=regime,
        init=init,
        imitate=imitate,
        validation_horizon=1800,
        physics=500,
        windows=24,
        horizon=50,
        validate=256,
        log=32,
        vertical=0.6,
    )


def labels():
    return [f"{recipe}-{seed}" for recipe in SCHEDULE for seed in SEEDS]


def load_run(base, label):
    path = base / label
    best = json.loads((path / "best.json").read_text())
    cfg = json.loads((path / "config.json").read_text())
    expected = config(label, Path(cfg["out"]).parent)
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError(f"Training settings inconsistent for {label}.")
    records = [json.loads(line) for line in (path / "scores.jsonl").read_text().splitlines()]
    assert records[-1]["step"] == expected["steps"] and records[-1]["phase"] == "tracking", label
    winner = min((r for r in records if "valid/score" in r), key=lambda r: r["valid/score"])
    assert winner["step"] == best["step"] and winner["valid/score"] == best["score"], label
    if not (path / "best.npz").is_file():
        raise FileNotFoundError(label)
    return cfg, best, records


def select(base, out):
    out.mkdir(parents=True, exist_ok=True)
    best = {label: load_run(base, label)[1] for label in labels()}
    winners = {}
    for family, allowed in FAMILIES.items():
        runs = [k for k in best if k.split("-")[0] in allowed]
        winner = min(runs, key=lambda k: best[k]["score"])
        dest = out / (family + ".npz")
        shutil.copyfile(base / winner / "best.npz", dest)
        winners[family] = dict(run=winner, **best[winner])
    # Compare the common validation objective before reading any test flight.
    # The lag curriculum has a different objective and its own deployment candidate.
    family = min(("finetune", "fresh", "random"), key=lambda key: winners[key]["score"])
    winners["selected"] = dict(family=family, **winners[family])
    shutil.copyfile(out / (family + ".npz"), out / "selected.npz")
    report = dict(
        winners=winners,
        training_steps=sum(v[0] * v[1] * 50 * len(SEEDS) for v in SCHEDULE.values()),
        imitation_steps=sum(v[0] * v[5] * 50 * len(SEEDS) for v in SCHEDULE.values()),
    )
    (out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--only", nargs="+", choices=labels())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--select", type=Path, metavar="DEST", help="Select from an existing complete suite"
    )
    args = parser.parse_args()
    if args.select:
        select(args.root, args.select)
        return
    for label in args.only or labels():
        cfg = config(label, args.root)
        target = Path(cfg["out"])
        if target.exists() and not args.dry_run:
            load_run(args.root, label)
            print("Verified complete", label)
            continue
        if (
            cfg["regime"] in ("lag", "rate")
            and not args.dry_run
            and not Path(cfg["init"]).is_file()
        ):
            raise FileNotFoundError(
                "First run " + label.replace("lag", "main").replace("rate", "random")
            )
        cmd = [sys.executable, "-m", "raptor.train"]
        for k, v in cfg.items():
            cmd.extend(["--" + k.replace("_", "-"), str(v)])
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
