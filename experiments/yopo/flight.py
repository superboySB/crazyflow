"""Full closed-loop MuJoCo raycasting and distance checks, with reproducible depth holes."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import jax
import mujoco
import numpy as np
from adapt import SOURCE

from crazyflow.yopo import evaluate, model


class Camera(evaluate.Scene):
    """Preserve the MuJoCo scene and optionally insert camera dropouts."""

    def depth(self) -> np.ndarray:
        """Return measured axial depth with masked regions set to maximum range."""
        depth = super().depth()
        if self.drop > 0:
            mask = self.rng.random((6, 10)) < self.drop
            # 15 rows become precisely 16 after evaluate.plan's nearest resize.
            depth = np.where(mask.repeat(15, 0).repeat(16, 1), np.float32(20), depth)
        return depth


def checkpoints(folder: Path) -> dict[str, Path]:
    """Include source weights alongside all paired final checkpoints."""
    config = json.loads((folder / "config.json").read_text())
    paths = {"source": SOURCE}
    for seed in config["seeds"]:
        for method in ("task", "jepa"):
            name = f"{method}-{seed}"
            paths[name] = folder / f"{name}.npz"
    return paths


def main() -> None:
    """Evaluate on identical map and sensor random streams."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("outputs/jepa-adapt"))
    parser.add_argument("--seed", type=int, default=8301)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--drop", type=float, default=0.25)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.drop < 1 or min(args.episodes, args.workers) < 1:
        parser.error("invalid conditions")
    paths = checkpoints(args.models)
    weights = {k: model.load(p) for k, p in paths.items()}
    output = args.models / f"flight-{args.drop:g}-{args.seed}.json"
    if output.exists():
        raise FileExistsError(output)
    results = []
    report = dict(
        jax=jax.__version__,
        mujoco=mujoco.__version__,
        seed=args.seed,
        episodes=args.episodes,
        drop=args.drop,
        timeout_s=25,
        sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in paths.items()},
        rows=results,
    )

    def flight(seed: int) -> dict:
        boxes = evaluate.columns(seed)
        scene = Camera(boxes, evaluate.GOAL)
        row = {}
        try:
            scene.drop = args.drop
            for name, w in weights.items():
                scene.rng = np.random.default_rng([seed, 1912])
                row[name] = evaluate.rollout(scene, w, report["timeout_s"])
            if len({x["initial_sha256"] for x in row.values()}) != 1:
                raise RuntimeError("Unpaired initial camera or state")
            return dict(
                seed=seed, map_sha256=hashlib.sha256(boxes.tobytes()).hexdigest(), results=row
            )
        finally:
            scene.close()

    start = monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(flight, range(args.seed, args.seed + args.episodes)):
            results.append(row)
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(output)
            print(
                round(monotonic() - start, 1),
                row["seed"],
                {
                    name: (v["sphere"], round(v["min_clearance_m"], 3), v["seconds"])
                    for name, v in row["results"].items()
                },
            )


if __name__ == "__main__":
    main()
