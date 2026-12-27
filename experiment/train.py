"""Train a causal, per-axis gust predictor on randomized windows from the upstream gust process."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from .observer import advance

T = 112


def batch(key, n, augment=True):
    keys = jax.random.split(key, 10)
    # Each sample is one axis. Offsets cover all 40 phases of the official hold.
    phase = jax.random.randint(keys[0], (1, n), 0, 40)
    level = jax.random.choice(keys[1], j.array([4.0, 8.0, 10.0]), (1, n))
    i = j.arange(T)[:, None] + phase
    target = jax.random.uniform(keys[2], (4, n), minval=-1.0, maxval=1.0) * level
    target = j.take_along_axis(target, i // 40, axis=0)
    initial = jax.random.uniform(keys[3], (n,), minval=-1.0, maxval=1.0) * level[0] * 0.55

    def step(x, b):
        y = x + 0.02 * (b - x)
        return y, y

    _, wind = jax.lax.scan(step, initial, target)
    # Differencing velocity couples neighboring measurement errors.
    eps = 0.002
    if augment:
        eps = eps + jax.random.uniform(keys[4], (1, n)) ** 3 * 0.06
    measured = wind + j.diff(jax.random.normal(keys[5], (T + 1, n)), axis=0) * eps
    if augment:
        impact = (
            jax.random.bernoulli(keys[6], 0.012, (T, n)) * jax.random.normal(keys[7], (T, n)) * 3.0
        )
        _, force = jax.lax.scan(lambda a, b: (0.57 * a + b, 0.57 * a + b), j.zeros(n), impact)
        measured += force
    return measured, wind


def objective(w, data):
    measured, truth = data

    def step(carry, sample):
        state = advance(j, w, *carry, sample)
        return state, state[0]

    zero = j.zeros_like(truth[0])
    _, pred = jax.lax.scan(step, (zero, zero), measured[:-1])
    error = pred - truth[1:]
    score = j.sqrt(error**2 + 0.001**2)
    return score.mean(), dict(mae=score.mean(), late_mae=j.abs(error[40:]).mean())


def init(key):
    keys = jax.random.split(key, 3)
    layers = [(5, 24), (24, 24), (24, 3)]
    return tuple(
        p
        for k, (a, b) in zip(keys, layers, strict=True)
        for p in (jax.random.normal(k, (a, b)) * 0.16, j.zeros((b,)))
    )


def run(a):
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "config.json").open("x") as f:
        json.dump(dict(**vars(a), device=jax.devices()[0].device_kind, horizon=T), f, indent=2)
    writer = EventFileWriter(str(folder))
    start = time.monotonic()
    key = jax.random.key(a.seed)
    w = init(jax.random.fold_in(key, 900000))
    opt = optax.chain(
        optax.clip_by_global_norm(3.0),
        optax.adam(optax.cosine_decay_schedule(a.lr, a.steps, alpha=0.04)),
    )
    state = opt.init(w)

    @jax.jit
    def learn(w, state, key):
        (loss, info), g = jax.value_and_grad(objective, has_aux=True)(
            w, batch(key, a.envs, not a.nominal)
        )
        updates, state = opt.update(g, state, w)
        return optax.apply_updates(w, updates), state, dict(loss=loss, **info)

    valid = jax.jit(lambda w: objective(w, batch(jax.random.key(912411), 4096, True))[1])

    def emit(tag, step, row):
        metrics = {k: float(v) for k, v in row.items()}
        if not np.isfinite(list(metrics.values())).all():
            raise FloatingPointError(metrics)
        writer.add_event(
            Event(
                wall_time=time.time(),
                step=step,
                summary=Summary(
                    value=[
                        Summary.Value(tag=tag + "/" + k, simple_value=v) for k, v in metrics.items()
                    ]
                ),
            )
        )
        with (folder / "scores.jsonl").open("a") as f:
            print(
                json.dumps(dict(step=step, tag=tag, seconds=time.monotonic() - start, **metrics)),
                file=f,
            )
        print(step, tag, metrics, round(time.monotonic() - start, 2), flush=True)

    best = float("inf")
    for i in range(a.steps + 1):
        if i % 128 == 0 or i == a.steps:
            row = valid(w)
            emit("valid", i, row)
            criterion = float(row["late_mae"] + 0.15 * row["mae"])
            if criterion < best:
                best = criterion
                np.savez(
                    folder / "observer.npz", **{f"p{k}": np.asarray(v) for k, v in enumerate(w)}
                )
                (folder / "best.json").write_text(json.dumps(dict(step=i, score=best)) + "\n")
        if i == a.steps:
            break
        w, state, stats = learn(w, state, jax.random.fold_in(key, i))
        if not i or (i + 1) % 64 == 0:
            emit("train", i + 1, stats)
    writer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=8192)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--out", default="outputs/force")
    run(p.parse_args())
