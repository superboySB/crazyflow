"""Paired test suites for the exported controllers, plus an RGB blackout ablation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .evaluate import evaluate, load_policy

SUITES = {
    "standard": (0.11, 1.0),
    "narrow": (0.08, 1.0),
    "gust": (0.11, 1.5),
    "combined": (0.08, 1.5),
}


def compare(checkpoints, out, seed, episodes, batch):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in checkpoints:
        kind, actor = load_policy(path)
        name = Path(path).stem
        if any(row["name"] == name for row in rows):
            raise ValueError(f"Duplicate policy name {name}")
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest() if actor else ""
        tests = dict(SUITES)
        if kind == "rgb":
            tests["blind"] = SUITES["standard"]
        for suite, (height, domain) in tests.items():
            metrics, raw = evaluate(
                (kind, actor),
                seed=seed,
                episodes=episodes,
                batch=batch,
                height=height,
                domain=domain,
                blind=suite == "blind",
            )
            row = {"name": name, "suite": suite, **metrics, "sha256": digest}
            print(
                name, suite, metrics["success"], "/", episodes, metrics["short_mae_mm"], flush=True
            )
            rows.append(row)
            np.savez_compressed(out / f"{name}-{suite}.npz", **raw)
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=714203)
    p.add_argument("--episodes", type=int, default=8192)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("checkpoints", nargs="*")
    a = p.parse_args()
    compare(
        a.checkpoints or ["pd", "observer", *sorted(Path("assets/policies").glob("*.npz"))],
        a.output,
        a.seed,
        a.episodes,
        a.batch,
    )


if __name__ == "__main__":
    main()
