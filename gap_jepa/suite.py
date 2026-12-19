"""Evaluate paired controllers with one compilation per sensor/geometry shape."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import numpy as np

from flight import actor, cem, shapes, sim

from . import report


def scenario_file(data: Path, split: str) -> Path:
    """Use the fixed dataset and disturbance pairing for both individual and shared actions."""
    if split == "orig":
        return Path("trajectory/data/test.npz")
    if split in ("test", "heldout"):
        return data / f"shapes/{split}.npz"
    return data / f"osjg/{split}.npz"


def evaluate(args: argparse.Namespace) -> None:
    """Re-run each requested split without changing its initial conditions or observations."""
    data = args.data
    jit = {
        kind: jax.jit(partial(shapes.fly, size=256, mode=kind, domain=0.25))
        for kind in ("gap", "cem")
    }
    for split in args.splits:
        scenario = scenario_file(data, split)
        plans = sim.load_plans(scenario, 2048)
        seed = report.ENVIRONMENT.get(split, 403)
        with np.load(scenario) as d:
            ids = d["sample_id"]
            family = d["family"] if "family" in d else d["nverts"]
            shape_seed = int(d["shape_seed"]) if "shape_seed" in d else -1
        if len(ids) != 2048:
            raise ValueError(f"Wrong sample count: {scenario}")
        plans = jax.device_put(plans)
        for name in args.methods:
            folder, arm = report.METHODS[name]
            mode = "cem" if arm == "cem" else ("gap" if folder.startswith("osjg") else "bc")
            penalty = -1.0 if name == "proposal" else 0.025
            run = jit["cem" if mode == "cem" else "gap"]
            dest = (args.out or data) / f"{folder}-{split}"
            dest.mkdir(exist_ok=True, parents=True)
            for model_seed in args.seeds:
                src = report.weights(data, name, model_seed)
                if folder.startswith("osjg"):
                    stats = json.loads(
                        (src.parent.parent if name.startswith("early") else src.parent)
                        .joinpath(src.stem + ".json")
                        .read_text()
                    )
                    if stats["args"]["steps"] != stats["history"][-1]["step"]:
                        raise ValueError(f"Incomplete selection: {src}")
                sha = report.digest(src)
                params = cem.load(src, penalty) if mode == "cem" else actor.load(src)
                rows = []
                for i in range(0, 2048, 256):
                    key = jax.random.fold_in(jax.random.key(seed), i)
                    batch = jax.tree.map(lambda x: x[i : i + 256], plans)
                    rows.append(jax.device_get(run(params, key, batch)))
                results = jax.tree.map(lambda *xs: np.concatenate(xs), *rows)
                if report.digest(src) != sha:
                    raise ValueError(f"Model changed: {src}")
                path = dest / src.name
                np.savez_compressed(
                    path,
                    **results,
                    family=family,
                    sample_id=ids,
                    seed=seed,
                    domain=0.25,
                    shape_seed=shape_seed,
                    batch=256,
                    mode=mode,
                    penalty=penalty,
                    sha256=sha,
                )
                print(path, int(results["success"].sum()), len(ids), flush=True)


def main() -> None:
    """Take an explicit subset to run parallel experiments on disjoint GPUs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("outputs"))
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--methods", choices=list(report.METHODS), nargs="+", default=list(report.METHODS)
    )
    p.add_argument("--seeds", type=int, nargs="+", choices=report.SEEDS, default=report.SEEDS)
    p.add_argument("--splits", nargs="+", choices=report.SPLITS, default=report.SPLITS)
    evaluate(p.parse_args())


if __name__ == "__main__":
    main()
