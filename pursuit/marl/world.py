"""Pretrain one closed-loop vehicle transition, never given teammate or target states."""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import optax

from pursuit.learning import Log, read

from . import common as c
from . import real

LOW = Path("release/tracking/best.npz")


def transition(model, x, ref, xi):
    """Fitted 100 ms macro-step, including the frozen 50 Hz tracking controller."""
    features = jnp.concatenate((x, ref, xi), -1)
    for w, b in model[:-1]:
        features = jax.nn.silu(features @ w + b)
    out = features @ model[-1][0] + model[-1][1]
    # A trapezoid skip captures the scale of translation. Its correction and
    # the next velocity, tilt, body rates, RPM and memory are all predicted.
    y = out[..., :14]
    dp = 0.05 * (x[..., :3] + y[..., :3]) + 0.01 * out[..., 14:]
    return y, dp


def collect(low, tables, key, n):
    a, b = jax.random.split(key)
    scene = c.train_scene(a, n)
    noise = 0.88 * jax.random.normal(b, (c.H, n, 3, 3))
    data = real.episode(low, tables, c.actor_init(0), scene, noise, "world")
    return tuple(v.reshape(c.H, n * 3, -1) for v in data) + (real.domain(scene).reshape(n * 3, -1),)


def simulate(model, x, refs, xi):
    def step(x, ref):
        y, dp = transition(model, x, ref, xi)
        return y, (y, dp)

    return jax.lax.scan(step, x, refs)[1]


def error(model, data, key, window, batch):
    x, refs, true, deltas, xi = data
    a, b = jax.random.split(key)
    agent = jax.random.randint(a, (batch,), 0, x.shape[1])
    start = jax.random.randint(b, (batch,), 0, c.H - window + 1)
    idx = start[None] + jnp.arange(window)[:, None]
    y, dp = simulate(model, x[start, agent], refs[idx, agent], xi[agent])
    state_error = y - true[idx, agent]
    step_error = dp - deltas[idx, agent]
    drift = jnp.cumsum(step_error, 0)
    weights = jnp.array([4] * 3 + [2] * 3 + [1] * 3 + [0.6] * 4 + [1])
    return (
        jnp.mean(weights * state_error**2) + 100 * jnp.mean(step_error**2) + 20 * jnp.mean(drift**2)
    )


def diagnostics(model, data):
    x, refs, true, deltas, xi = data
    y, dp = simulate(model, x[0], refs, xi)
    drift = jnp.cumsum(dp - deltas, axis=0)

    def rmse(x):
        return jnp.sqrt(jnp.mean(jnp.sum(x**2, -1)))

    metrics = {}
    for n in (1, 5, 10, 20, 80):
        metrics[f"model/position_rmse_{n}"] = rmse(drift[n - 1])
        metrics[f"model/velocity_rmse_{n}"] = rmse(y[n - 1, :, :3] - true[n - 1, :, :3])
    return metrics


def train(cfg, folder):
    low, meta = read(LOW)
    folder = Path(folder)
    log = Log(folder, dict(**cfg, device=str(jax.devices()[0])))
    seed = cfg["seed"]
    rng = jax.random.key(seed)
    start = time.monotonic()
    run = jax.jit(lambda key: collect(low, meta["tables"], key, cfg["valid_worlds"]))
    datasets = [
        jax.block_until_ready(run(jax.random.fold_in(rng, i)))
        for i in range(1 + cfg["train_worlds"] // cfg["valid_worlds"])
    ]
    valid = datasets[0]
    data = tuple(
        jnp.concatenate(v, axis=1 if i < 4 else 0) for i, v in enumerate(zip(*datasets[1:]))
    )
    jax.block_until_ready(data)
    gather = time.monotonic() - start
    print("Crazyflow collection seconds", gather, flush=True)
    model = c.network(jax.random.key(seed + 1), [23, 128, 128, 128, 17], 0.5)
    schedule = optax.cosine_decay_schedule(cfg["lr"], cfg["updates"], alpha=0.1)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    state = opt.init(model)

    @jax.jit
    def update(model, state, data, key):
        loss, grad = jax.value_and_grad(error)(model, data, key, cfg["horizon"], cfg["batch"])
        updates, state = opt.update(grad, state)
        return optax.apply_updates(model, updates), state, loss

    check = jax.jit(diagnostics)
    best = float("inf")
    for i in range(1, cfg["updates"] + 1):
        model, state, loss = update(model, state, data, jax.random.fold_in(rng, i + 10000))
        if i == 1 or i % 400 == 0 or i == cfg["updates"]:
            metrics = jax.device_get(check(model, valid))
            metric = float(metrics["model/position_rmse_10"])
            if metric < best:
                best = metric
                c.save(folder / "best.npz", model, step=i, result=best)
                (folder / "accuracy.json").write_text(
                    json.dumps({"step": i, **{k: float(v) for k, v in metrics.items()}}, indent=2)
                    + "\n"
                )
            log.write(i, dict(loss=loss, **metrics, wall_s=time.monotonic() - start))
    log.writer.close()
    total = time.monotonic() - start
    (folder / "timing.json").write_text(
        json.dumps(
            dict(
                collect_s=gather,
                fit_s=total - gather,
                total_s=total,
                team_steps=(cfg["train_worlds"] + cfg["valid_worlds"]) * c.H,
            ),
            indent=2,
        )
        + "\n"
    )
