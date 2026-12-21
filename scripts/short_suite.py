"""Run matched short-route policies with the original band evaluation protocol."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.room_suite import ROOT, STATIC


def export_models(folder, destination, seeds):
    from scripts.export_metric import export

    for seed in seeds:
        path = folder / f"wp-{seed}"
        choice = json.loads((path / "selected.json").read_bytes())
        epochs = [json.loads(row) for row in (path / "metrics.jsonl").read_text().splitlines()]
        best = min(epochs, key=lambda row: row["val"]["selection"])
        if (
            choice["epoch"] != best["epoch"]
            or choice["seed"] != seed
            or abs(choice["val"]["selection"] - best["val"]["selection"]) > 1e-5
            or hashlib.sha256((path / "best.pt").read_bytes()).hexdigest() != choice["sha256"]
        ):
            raise ValueError("Expected validation-selected weights")
        export(folder, destination, choice)


def commands(args):
    root, method = args.root, args.method
    training = root / "upper" / method
    exported = ROOT / "assets/short" / method if args.published else root / "export" / method
    data, source = args.nav / "data", args.nav / "refs/ScaleNav"
    text = args.nav / "runs/dec20/poses"
    port = args.port if args.port is not None else (24901 if method == "jepa" else 24911)
    if args.stage == "train":
        return [
            [
                "train_metric",
                "--root",
                data / "full",
                "--source",
                source,
                "--dual",
                "--centered",
                "--compass",
                "--short-routes",
                "--siglip-text",
                text / "train-siglip.pt",
                "--output",
                training,
                "--seeds",
                *args.seeds,
                *(["--supervised-only"] if method == "bc" else []),
            ]
        ]
    binding = [
        "--checkpoints",
        exported,
        "--tof-checkpoint",
        ROOT / "assets/tof" / (STATIC + ".pt"),
    ]
    if args.stage == "serve":
        return [
            [
                "serve_metric",
                *binding,
                "--models",
                args.nav / "models",
                "--text",
                text / "eval-siglip.pt",
                "--mirrored",
                text / "eval-siglip.pt",
                "--controller",
                "transition",
                "--tracker",
                "copy",
                "--cuda-graph",
                "--seeds",
                *args.seeds,
                "--port",
                port,
            ]
        ]
    group = "first" if args.seeds == [1] else "rest"
    folder = root / "eval" / method / group
    sim = [
        "evaluate_waypoint",
        "--source",
        source,
        "--data",
        data / "interior",
        "--output",
        folder,
        *binding,
        "--range-geometry",
        "clearance",
        "--braking-band",
        "--shards",
        args.shards,
    ]
    policies = []
    for idx, seed in enumerate(args.seeds):
        policies.extend(["--policy", f"wp-net-{seed}=http://127.0.0.1:{port + idx}"])
    return [[*sim, "--shard", i, *policies] for i in range(args.shards)] + [[*sim, "--merge"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "export", "serve", "eval"))
    p.add_argument("method", choices=("jepa", "bc"))
    p.add_argument("--root", type=Path, default=Path("/nav/runs/dec21/short"))
    p.add_argument("--nav", type=Path, default=Path("/nav"))
    p.add_argument("--seeds", type=int, nargs="+", default=[1])
    p.add_argument("--port", type=int)
    p.add_argument("--shards", type=int, default=8)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--published", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not 1 <= a.jobs <= a.shards <= 45 or a.shards < 2:
        p.error("Check job and shard counts")
    if a.published and a.stage not in ("serve", "eval"):
        p.error("Published checkpoints can only be served or evaluated")
    if len(a.seeds) != len(set(a.seeds)) or not set(a.seeds) <= set(range(3)):
        p.error("Use distinct seed IDs in 0..2")
    if a.stage in ("serve", "eval") and a.seeds not in ([1], [0, 2]):
        p.error("Use --seeds 1 for the first run or --seeds 0 2 for the replication")
    if a.seeds == [0, 2] and a.port is None:
        a.port = 24902 if a.method == "jepa" else 24912
    if a.stage == "export":
        if not a.dry_run:
            export_models(a.root / "upper" / a.method, a.root / "export" / a.method, a.seeds)
        return

    def execute(row):
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / (row[0] + ".py")), *map(str, row[1:])]
        print(" ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)

    rows = commands(a)
    if a.stage == "eval":
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(execute, rows[:-1]))
        rows = rows[-1:]
    execute(rows[0])


if __name__ == "__main__":
    main()
