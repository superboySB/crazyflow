"""Counterfactual on matched flights. No extra training or future wind access."""

import argparse
import csv
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import evaluate, loop, measure, plant, task


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actors", nargs="+")
    cli.add_argument("--envs", type=int, default=64)
    cli.add_argument("--seed", type=int, default=19216)
    cli.add_argument("--out", default="outputs/latency")
    a = cli.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    actors = [evaluate.get_actor(t) for t in a.actors]
    if not all(method == "bptt" for _, method, _ in actors):
        raise ValueError("This paired study uses the residual bptt policy.")
    model = plant.setup()
    times = (40, 60, 80, 120)
    dt_ms = 2 * task.TICKS

    def fly(s, p, delay, predict):
        return measure.fly(
            model,
            s._replace(delay=j.full_like(s.delay, delay)),
            p,
            "bptt",
            buffer=1 + max(times) // dt_ms,
            predict=predict,
        )

    run = jax.jit(fly)
    samples = {}
    rows = []
    for name in task.NAMES:
        s = loop.scene(evaluate.key_for(a.seed, name), a.envs, name, "stress")
        for label, _, p in actors:
            for ms in times:
                ticks = ms // dt_ms
                variants = [("uncompensated", 0), ("predicted", ticks)]
                if ms == 80:
                    variants.extend([("assumed60", 60 // dt_ms), ("assumed100", 100 // dt_ms)])
                for condition, predict in variants:
                    data = jax.device_get(run(s, p, ticks, predict))
                    columns = sorted(data)
                    values = np.stack([data[k] for k in columns], -1)
                    if not np.isfinite(values).all():
                        raise ValueError((label, name, ms))
                    samples[f"{label}/{name}/{ms}/{condition}"] = values
                    rows.append(
                        dict(
                            actor=label,
                            task=name,
                            seed=a.seed,
                            n=a.envs,
                            ms=ms,
                            mode=condition,
                            **{k: v.mean() for k, v in data.items()},
                        )
                    )
        print(name, "done", flush=True)
    with (out / "delay.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / "delay.npz", columns=columns, **samples)
    for ms in times:
        for mode in sorted({r["mode"] for r in rows if r["ms"] == ms}):
            part = [r for r in rows if r["ms"] == ms and r["mode"] == mode]
            print(
                ms,
                mode,
                *(f"{k}={np.mean([r[k] for r in part]):.6f}" for k in ["error", "success"]),
            )


if __name__ == "__main__":
    main()
