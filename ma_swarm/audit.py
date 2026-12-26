"""Replay every selected actor and compare batched validation with single-seed flight."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import evaluate, network, task, train


def inspect(root):
    """Use precisely the validation scenes, never the held-out test scenes."""
    cfg = evaluate.read(root / "mappo" / "config.json")
    seeds = cfg["seeds"]
    scenes = train.validation_batch(len(seeds), cfg["valid"])
    single = jax.jit(task.evaluate)
    methods = list(evaluate.METHODS)
    if (root / "mabptt_time").is_dir():
        methods.extend(["mappo_520", "mabptt_time"])
    if (root / "mappo_wm_long").is_dir():
        methods.append("mappo_wm_long")
    checks = {}
    for method in methods:
        folder = root / method
        records = evaluate.read(
            (root / "mappo" if method == "mappo_520" else folder) / "history.json"
        )
        if method == "mappo_520":
            records = [r for r in records if r["step"] <= 520]
        if method == "mabptt_time":
            spec = evaluate.read(folder / "config.json")
            records = [r for r in records if r["elapsed_s"] + spec["model_s"] <= spec["cutoff_s"]]
        actors = [network.load(folder / str(seed) / "best.npz") for seed in seeds]
        batched = train.validate(jax.tree.map(lambda *x: j.stack(x), *actors), scenes)
        measurements = []
        for index, (seed, actor) in enumerate(zip(seeds, actors, strict=True)):
            row = evaluate.best(records, seed)
            state = jax.tree.map(lambda x: x[index], scenes)
            stats = jax.tree.map(lambda x: float(x.mean()), single(actor, state))
            # Allow numerical drift near a safety boundary. Report actual differences.
            item = dict(
                seed=seed, step=row["step"], success=stats["success"], reward=stats["reward"]
            )
            for kind, ref in (
                ("batch", jax.tree.map(lambda x: float(x[index]), batched)),
                ("history", row),
            ):
                for key, tol in (
                    ("reward", 0.015),
                    ("travel", 0.01),
                    ("success", 1 / cfg["valid"]),
                ):
                    diff = abs(stats[key] - ref[key])
                    if not np.isfinite(diff) or diff > tol:
                        raise ValueError((method, seed, kind, key, stats[key], ref[key]))
                    item[kind + "_" + key + "_abs"] = diff
            measurements.append(item)
        checks[method] = measurements
        print(
            method,
            "maximum return difference",
            max(x["batch_reward_abs"] for x in measurements),
            "vs history",
            max(x["history_reward_abs"] for x in measurements),
            flush=True,
        )
    return dict(backend=jax.default_backend(), validation_key=cfg["valid_key"], checks=checks)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=Path("docs/ma_swarm/release"))
    parser.add_argument("--out", type=Path, default=Path("outputs/ma/audit.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    network.report(args.out, inspect(args.release))
