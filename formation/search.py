"""Twenty normalized uniform reward vectors following scripts/train_weight.py."""

import csv
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import episode, rl, task
from .log import Log

NAMES = ("formation", "obstacle", "forward", "smooth")


def candidates(n):
    """Reproduce the normalized random vectors from the upstream solver."""
    weights = np.random.RandomState(1).rand(n, 4)
    return weights / weights.sum(axis=1, keepdims=True)


def sweep(args, cfg, tables):
    """Equal initialization, trajectories' random keys and optimizer budgets for all weights."""
    init, update, _ = rl.create(cfg, tables)
    key = jax.random.key(270478)
    scene = task.scenes(jax.random.key(120704), cfg["validation"], cfg["shape"], 10, 2, 0.5)

    @jax.jit
    def validate(actor):
        m, _ = episode.rollout(actor, tables, key, scene, cfg["shape"], sensor=cfg["sensor"])
        res = {
            name: m[name].mean()
            for name in ("success", "clean", "slot_error", "motor_change", "close_formation")
        }
        res["score"] = (
            res["success"]
            + 0.08 * res["close_formation"]
            - 0.25 * res["slot_error"]
            - 0.30 * res["motor_change"]
        )
        res.update(dict(zip(NAMES, m["terms"].mean(0))))
        return res

    folder = args.root
    log = Log(
        folder,
        dict(
            config=cfg,
            tables=tables,
            candidates=args.candidates,
            seed=508,
            validation_key=120704,
            device=jax.devices()[0].device_kind,
        ),
    )
    rows = []
    start = time.perf_counter()
    for index, vector in enumerate(candidates(args.candidates)):
        params = init(508)
        weights = jnp.asarray(vector, dtype=jnp.float32)
        for i in range(cfg["updates"]):
            params, stats = update(
                params, jax.random.fold_in(key, i), 10, 2, cfg["randomization"], weights
            )
            jax.block_until_ready(stats)
        scores = {k: float(v) for k, v in validate(params[0]).items()}
        if not np.isfinite(list(scores.values())).all():
            raise FloatingPointError(scores)
        row = dict(
            index=index,
            **{"w_" + name: v for name, v in zip(NAMES, vector)},
            **scores,
            frames=(index + 1) * cfg["batch"] * task.STEPS * cfg["updates"],
            elapsed_s=time.perf_counter() - start,
        )
        rows.append(row)
        log.write(index, row)
    chosen = max(rows, key=lambda r: r["score"])
    log.writer.close()
    with (folder / "weights.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    output = {
        "index": chosen["index"],
        "weights": [chosen["w_" + s] for s in NAMES],
        "score": chosen["score"],
        "channels": NAMES,
        "frames": rows[-1]["frames"],
        "elapsed_s": rows[-1]["elapsed_s"],
    }
    (folder / "selection.json").write_text(json.dumps(output, indent=2) + "\n")
