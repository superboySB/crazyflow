"""Evaluate the single-image policies using the original YOPO controller and MuJoCo camera."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import jax
import mujoco
import numpy as np

from crazyflow.yopo import evaluate, model


def paths(folder: Path) -> dict[str, Path]:
    """Select all final policies, with the same unmodified source for reference."""
    config = json.loads((folder / "config.json").read_text())
    files = {"source": evaluate.DEFAULT}
    for seed in config["seeds"]:
        for label in config["methods"]:
            name = f"{label}-{seed}"
            files[name] = folder / f"{name}.npz"
    return files


class MissingDepth(evaluate.Scene):
    """Modify only the returned depth, leaving MuJoCo geometry and collision tests intact."""

    def depth(self) -> np.ndarray:
        """Drop patches independently on each camera update."""
        depth = super().depth()
        mask = self.rng.random((6, 10)) < self.drop
        # A 15x16 rectangle becomes 16x16 with YOPO's nearest-neighbour row selection.
        return np.where(mask.repeat(15, axis=0).repeat(16, axis=1), np.float32(20.0), depth)


def main() -> None:
    """Measure matched policies on identical scene and mask streams."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("outputs/yopo-official"))
    parser.add_argument("--episodes", type=int, default=18)
    parser.add_argument("--seed", type=int, default=15401)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--drop", type=float, default=0.65)
    args = parser.parse_args()
    if min(args.episodes, args.workers) < 1 or not 0 <= args.drop < 1:
        parser.error("Invalid map count, worker count or dropout rate")
    out = args.models / f"flight-{args.drop:g}-{args.seed}.json"
    if out.exists():
        raise FileExistsError(out)
    files = paths(args.models)
    policies = {name: model.load(file) for name, file in files.items()}
    records = []
    report = dict(
        jax=jax.__version__,
        mujoco=mujoco.__version__,
        drop=args.drop,
        timeout_s=25,
        seed=args.seed,
        episodes=args.episodes,
        workers=args.workers,
        sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in files.items()},
        rows=records,
    )

    def rollout(seed: int) -> dict:
        boxes = evaluate.columns(seed)
        scene = MissingDepth(boxes, evaluate.GOAL)
        scene.drop = args.drop
        results = {}
        try:
            for name, weights in policies.items():
                scene.rng = np.random.default_rng([seed, 5472])
                results[name] = evaluate.rollout(scene, weights, report["timeout_s"])
            if len({v["initial_sha256"] for v in results.values()}) != 1:
                raise ValueError(f"Unpaired observations at {seed}")
            return dict(
                seed=seed, map_sha256=hashlib.sha256(boxes.tobytes()).hexdigest(), results=results
            )
        finally:
            scene.close()

    start = monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(rollout, range(args.seed, args.seed + args.episodes)):
            records.append(row)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(out)
            print(
                f"{monotonic() - start:.1f}",
                row["seed"],
                {
                    name: (v["sphere"], round(v["min_clearance_m"], 3), v["seconds"])
                    for name, v in row["results"].items()
                },
            )


if __name__ == "__main__":
    main()
