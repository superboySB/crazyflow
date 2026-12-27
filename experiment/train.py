"""BPTT on sequences of delayed visual fixes, independent of the PhysX contact backend."""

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

from .filter import update

T = 48
# pipe elevation + docked CG + camera mount z - plate elevation (m), horizontal attitude.
DOCK_RANGE = 0.55 + 0.406 - 0.035 - 0.0085


def batch(key, n, augment=True):
    keys = jax.random.split(key, 10)
    shape = (T, n, 1)

    def noise(i):
        return jax.random.normal(keys[i], (T, n, 3))

    # Time elapsed between accepted images. The official camera runs at 4 or 15 Hz.
    interval = j.where(jax.random.bernoulli(keys[0], 0.5, (1, n, 1)), 0.25, 27.0 / 400)
    skipped = jax.random.bernoulli(keys[1], 0.16, shape) if augment else j.zeros(shape, dtype=bool)
    dt = interval * (1 + skipped)
    t = j.cumsum(dt, 0)
    span = jax.random.uniform(keys[2], (1, n, 1), minval=3.5, maxval=9.0)
    h = j.maximum(0.0, 2.15 * (1.0 - t / span)) + DOCK_RANGE
    # Difference between true position and trapezoidal integral of noisy measured velocity.
    # For the supplied 0.02 m/s iid velocity error and 400 Hz samples,
    # the noise standard deviation over dt is approximately .02 * sqrt(dt / 400).
    drift = 0.02 * j.sqrt(dt / 400) * noise(3)
    if augment:
        drift += 0.002 * dt * jax.random.normal(keys[4], (1, n, 3))
    truth = j.cumsum(drift, axis=0)
    mult = jax.random.uniform(keys[5], (1, n, 1), minval=0.6, maxval=1.6) if augment else 1.0
    err = mult * (0.004 + 0.012 * h * h) * noise(6) * j.array([1.0, 1.0, 1.5])
    if augment:
        err += jax.random.bernoulli(keys[7], 0.035, shape) * 0.04 * noise(8)
    obs = truth + err
    height = j.maximum(h + err[:, :, 2:3] - DOCK_RANGE, 0.0)
    return obs, truth, height, dt


def objective(w, data):
    obs, truth, h, dt = data

    def step(carry, sample):
        z, height, delay, i = sample
        result = update(j, w, *carry, z, height, delay, i)
        return result, result[0]

    _, pred = jax.lax.scan(
        step, (obs[0], j.full_like(obs[0], 0.02)), (obs[1:], h[1:], dt[1:], j.arange(1, T))
    )
    sq = ((pred - truth[1:]) * 1000.0) ** 2
    # Stress near-contact horizontal error. No in-simulator measurements are used as targets.
    pixel = j.sqrt(sq[..., :2].sum(-1))
    loss = j.sqrt(1.0 + sq).mean(-1) * (1.0 + 3.0 * (h[1:, :, 0] < 0.4))
    return loss.mean(), dict(
        horizontal_mm=pixel.mean(), late_mm=j.sqrt(sq[-6:, :, :2].sum(-1)).mean()
    )


def init(key):
    keys = jax.random.split(key, 3)
    layers = [(5, 24), (24, 24), (24, 1)]
    return tuple(
        p
        for k, (a, b) in zip(keys, layers, strict=True)
        for p in (jax.random.normal(k, (a, b)) * 0.16, j.zeros((b,)))
    )


def run(a):
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "config.json").open("x") as f:
        json.dump(
            dict(**vars(a), dock_range=DOCK_RANGE, device=jax.devices()[0].device_kind, horizon=T),
            f,
            indent=2,
        )
    writer = EventFileWriter(str(folder))
    start = time.monotonic()
    key = jax.random.key(a.seed)
    w = init(jax.random.fold_in(key, 900000))
    opt = optax.chain(
        optax.clip_by_global_norm(3.0),
        optax.adam(optax.cosine_decay_schedule(0.003, a.steps, alpha=0.04)),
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
            criterion = float(row["late_mm"] + 0.15 * row["horizontal_mm"])
            if criterion < best:
                best = criterion
                np.savez(folder / "gain.npz", **{f"p{k}": np.asarray(v) for k, v in enumerate(w)})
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
    p.add_argument("--nominal", action="store_true")
    p.add_argument("--out", default="outputs/filter")
    run(p.parse_args())
