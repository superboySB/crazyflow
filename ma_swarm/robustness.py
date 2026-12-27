"""Repeat the wind sweep and separate violations from missed goals."""

import argparse
from pathlib import Path

import jax
import numpy as np

from . import evaluate, task, trials
from . import network as nn


def run(root, out):
    spec = evaluate.read(out / "scores.json")
    trials_spec = trials.design(root)
    assert spec["seeds"] == trials_spec["seeds"] and spec["key"] == trials.TEST
    n = spec["n"]
    base = trials.repeat(trials.scenes(n)["stress"], len(spec["seeds"]))
    run_batch = jax.jit(jax.vmap(task.evaluate))
    report = {}
    for method, pick in spec["groups"]["full"].items():
        actors = trials.stack([nn.load(p) for p in trials.weights(root, trials_spec, method, pick)])
        rows = []
        for idx, limit in enumerate(spec["sweep"]):
            s = base._replace(wind=base.wind * (limit / 0.5))
            result = jax.device_get(run_batch(actors, s))
            unsafe = ~result["safe"]
            missed = ~result["reached"]
            cases = dict(
                success=result["success"],
                unsafe_only=unsafe & ~missed,
                missed_only=missed & ~unsafe,
                both=unsafe & missed,
                pair=result["pair"],
                obstacle=result["obstacle"],
                bounds=result["bounds"],
            )
            row = {name: value.sum(-1).tolist() for name, value in cases.items()}
            row["mean_error"] = result["distance"].mean(-1).tolist()
            row["delta"] = (np.array(row["success"]) - spec["sweep_counts"][method][idx]).tolist()
            rows.append(row)
        report[method] = rows
        print(
            method,
            "highest wind",
            {k: sum(v) for k, v in rows[-1].items() if k != "mean_error"},
            flush=True,
        )
    nn.report(
        out / "robustness.json",
        dict(
            backend=jax.default_backend(),
            n=n,
            seeds=spec["seeds"],
            sweep=spec["sweep"],
            counts=report,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release", type=Path, default=trials.ROOT)
    p.add_argument("--out", type=Path, default=trials.OUT)
    args = p.parse_args()
    run(args.release, args.out)
