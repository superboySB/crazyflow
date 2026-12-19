"""Re-fly recurrent controllers and action means on the six previous tasks."""

import argparse
import json
from functools import partial
from pathlib import Path

import jax
import numpy as np

from flight import shapes, sim

from . import actor, ensemble, report, suite
from .visual_report import BODY, DEV, GROUPS, OLD, paths


def run(args: argparse.Namespace) -> None:
    """Use matched physical starts for all methods, preserving original batch random keys."""
    controllers = {}
    for name in args.methods:
        files = paths(name, args.release)
        if not args.release:
            for path in files:
                metadata = json.loads(path.with_suffix(".json").read_text())
                if metadata["history"][-1]["step"] != metadata["args"]["steps"]:
                    raise ValueError(f"Training still running: {path}")
        controllers[name] = (
            [actor.load(f) for f in files],
            ensemble.load(files),
            [report.digest(f) for f in files],
        )
    single = jax.jit(partial(shapes.fly, size=256, mode="gap"))
    args.out.mkdir(exist_ok=True, parents=True)
    for split in args.splits:
        scenario = suite.scenario_file(Path("outputs"), split)
        batch = sim.load_plans(scenario, 2048)
        for k in ("pos", "vel", "quat_xyzw", "thrust"):
            batch[k] = batch[k][:, :1]
        plans = jax.device_put(batch)
        seed = report.ENVIRONMENT.get(split, 403)
        with np.load(scenario) as d:
            metadata = {
                "sample_id": d["sample_id"],
                "family": d["family"] if "family" in d else d["nverts"],
                "shape_seed": d["shape_seed"] if "shape_seed" in d else -1,
            }
        if len(metadata["sample_id"]) != 2048:
            raise ValueError("Incorrect number of episodes")
        for name, (net, vote, sha) in controllers.items():
            rows = []
            for domain in report.DOMAIN:
                episodes = []
                for k, p in enumerate([*net, vote]):
                    f = single if k < len(net) else ensemble.fly
                    chunks = []
                    for i in range(0, 2048, 256):
                        key = jax.random.fold_in(jax.random.key(seed), i)
                        samples = jax.tree.map(lambda v: v[i : i + 256], plans)
                        chunks.append(jax.device_get(f(p, key, samples, domain=domain)))
                    episodes.append(jax.tree.map(lambda *a: np.concatenate(a), *chunks))
                rows.append(jax.tree.map(lambda *a: np.stack(a), *episodes))
            data = jax.tree.map(lambda *a: np.stack(a), *rows)
            np.testing.assert_array_equal(
                sha, [report.digest(f) for f in paths(name, args.release)]
            )
            dest = args.out / f"{name}-{split}.npz"
            np.savez_compressed(
                dest,
                **data,
                **metadata,
                sha=sha,
                method=name,
                split=split,
                seed=seed,
                domain=report.DOMAIN,
            )
            print(
                dest, data["success"][:, :5].sum((1, 2)), data["success"][:, 5].sum(1), flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--methods", choices=[*OLD, *GROUPS, *DEV, *BODY], nargs="+", default=[*OLD, *GROUPS]
    )
    p.add_argument("--release", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/osjg/visual"))
    p.add_argument("--splits", nargs="+", choices=report.SPLITS, default=report.SPLITS)
    run(p.parse_args())
