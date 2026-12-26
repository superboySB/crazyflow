"""Antithetic evolution strategies on the twelve final biases with full-episode feedback."""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from .physics import setup
from .task import rollout
from .train import VALIDATION_SEED, load, log, save, validation_metrics, write_json


def tune(args):
    net, model, source_step = load(args.weights)
    physical, control = setup(model)
    bias = net[-1][1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {
        "source_update": source_step,
        "validation_seed": VALIDATION_SEED,
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
    }
    write_json(out / "config.json", config)

    def actor(b):
        return (*net[:-1], (net[-1][0], b))

    def evaluate(b, key, suite, n):
        r = rollout(actor(b), key, n, physical, control, suite)
        success, full, hits, reward = validation_metrics(r)
        return 50.0 * success + hits + reward / 1000.0, success, full, hits

    @jax.jit
    def update(key, b, sigma):
        a, k1, k2 = jax.random.split(key, 3)
        dz = jax.random.normal(a, (args.pairs, 12))
        noise = jnp.concatenate([dz, -dz], axis=0)
        population = b[None] + noise * sigma

        # Every candidate sees the same initial states within a suite and update.
        def gust(x):
            return evaluate(x, k1, "gust", args.episodes)[0]

        def lag(x):
            return evaluate(x, k2, "lag", args.episodes)[0]

        scores = jax.vmap(gust)(population) * 0.65 + jax.vmap(lag)(population) * 0.35
        weights = (scores - scores.mean()) / jnp.maximum(scores.std(), 0.01)
        return (
            b + (0.35 * sigma) * (weights[:, None] * noise).mean(axis=0),
            scores.max(),
            scores.mean(),
        )

    @jax.jit
    def validate(b):
        return tuple(
            evaluate(b, jax.random.key(VALIDATION_SEED), suite, args.validation_size)
            for suite in ("gust", "lag")
        )

    writer = EventFileWriter(str(out / "tensorboard"))
    start = time.monotonic()
    history = []
    best = -np.inf
    try:
        for i in range(args.iterations + 1):
            if i:
                sigma = args.sigma * (1.0 - (i / args.iterations) * (5.0 / 7.0))
                bias, top, avg = update(jax.random.key(args.seed + i), bias, sigma)
                log(
                    writer,
                    i,
                    {
                        "train/best_candidate": top,
                        "train/mean_candidate": avg,
                        "train/sigma": sigma,
                    },
                )
            if i % 5 == 0 or i == args.iterations:
                results = np.asarray(validate(bias))
                quality = float(results[0, 0] * 0.65 + results[1, 0] * 0.35)
                metrics = {
                    "quality": quality,
                    "gust": float(results[0, 1]),
                    "lag": float(results[1, 1]),
                }
                history.append(dict(step=i, **metrics))
                log(writer, i, {"validation/" + k: v for k, v in metrics.items()})
                writer.flush()
                if quality > best:
                    best = quality
                    save(out / "best.npz", actor(bias), model, i)
                print(i, metrics, flush=True)
        write_json(
            out / "selection.json",
            {
                "best": max(history, key=lambda x: x["quality"]),
                "elapsed_seconds": time.monotonic() - start,
                "history": history,
            },
        )
    finally:
        writer.close()
