"""Full BPTT through Crazyflow and TensorBoard checkpoint selection."""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import actor, plant


class Log:
    def __init__(self, folder, metadata):
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=False, parents=True)
        self.writer = EventFileWriter(str(self.folder / "tensorboard"))
        self.metadata = metadata
        (self.folder / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def write(self, step, scalars):
        vals = [Summary.Value(tag=k, simple_value=float(x)) for k, x in scalars.items()]
        self.writer.add_event(Event(wall_time=time.time(), step=step, summary=Summary(value=vals)))
        self.writer.flush()
        print(step, " ".join(f"{k}={float(v):.5f}" for k, v in scalars.items()), flush=True)

    def checkpoint(self, params, step, result):
        values = dict(step=step, result=float(result), meta=json.dumps(self.metadata))
        values.update({f"p{i}": np.asarray(p) for i, p in enumerate(jax.tree.leaves(params))})
        np.savez(self.folder / "best.npz", **values)


def read(path):
    with np.load(path, allow_pickle=False) as d:
        net = [(jnp.asarray(d[f"p{i}"]), jnp.asarray(d[f"p{i + 1}"])) for i in (0, 2, 4)]
        return net, json.loads(str(d["meta"]))


def tracking(net, key, tables, batch, horizon):
    """Curriculum for acquiring the velocity primitive. No clipping of tracking errors."""
    keys = jax.random.split(key, 10)
    shape = (batch, 1, 3)

    def uniform(i, extent):
        return jax.random.uniform(keys[i], shape, minval=-1, maxval=1) * jnp.asarray(extent)

    def ref(i):
        x = uniform(i, [1.0, 1.0, 0.68])
        return x * jax.lax.rsqrt(jnp.maximum(1.0, jnp.sum(x * x, -1, keepdims=True)))

    vel = ref(0) * 0.7
    data = plant.initialize(
        tables,
        jnp.zeros(shape).at[..., 2].set(2),
        vel,
        uniform(1, 0.11),
        1 + uniform(2, [0.04, 0.04, 0.1]),
        uniform(3, 0.2),
    )
    a, b = ref(4), ref(5)
    switch = jax.random.randint(keys[6], (batch, 1, 1), horizon // 3, horizon + 2)

    def step(carry, t):
        data, prev = carry
        target = jnp.where(t < switch, a, b)
        cmd, x = actor.command(net, data.states, target, prev, tables[0])
        data = plant.advance(data, cmd, tables[0], 10, speed_cap=False)
        error = jnp.sum((data.states.vel - target) ** 2, -1)
        reg = 0.004 * jnp.sum(x * x, -1) + 0.01 * jnp.sum((x - prev) ** 2, -1)
        reg += 0.00035 * jnp.sum(data.states.ang_vel**2, -1)
        return (data, x), (error + reg, error)

    _, (cost, error) = jax.lax.scan(
        jax.checkpoint(step), (data, jnp.zeros_like(vel)), jnp.arange(horizon)
    )
    return cost.mean(), jnp.sqrt(error.mean())


def pretrain(cfg, tables, folder):
    seed, batch, epochs = cfg["seed"], cfg["batch"], cfg["updates"]
    log = Log(folder, dict(training=cfg, tables=tables))
    key = jax.random.key(seed)
    net = actor.init_actor(key)
    schedule = optax.warmup_cosine_decay_schedule(
        0.0003, cfg["lr"], min(40, epochs // 5), epochs, end_value=cfg["lr"] * 0.05
    )
    opt = optax.chain(optax.clip_by_global_norm(1), optax.adam(schedule))
    state = opt.init(net)

    def task(params, k):
        return tracking(params, k, tables, batch, cfg["horizon"])

    @jax.jit
    def update(net, state, key):
        (loss, rmse), g = jax.value_and_grad(task, has_aux=True)(net, key)
        updates, state = opt.update(g, state)
        return optax.apply_updates(net, updates), state, loss, rmse, optax.global_norm(g)

    val = jax.jit(task)
    val_key = jax.random.key(92816)
    best = float("inf")
    start = time.monotonic()
    for i in range(1, epochs + 1):
        net, state, loss, rmse, grad = update(net, state, jax.random.fold_in(key, i))
        if i == 1 or i % cfg["log_every"] == 0 or i == epochs:
            metrics = dict(loss=loss, rmse=rmse, grad=grad, lr=schedule(i - 1))
            if not np.isfinite(float(loss) + float(grad)):
                raise FloatingPointError(f"Nonfinite update {i}")
            if i % cfg["validate_every"] == 0 or i == epochs:
                vl, vr = val(net, val_key)
                metrics.update(val_loss=vl, val_rmse=vr)
                if float(vl) < best:
                    best = float(vl)
                    log.checkpoint(net, i, best)
            metrics["wall_s"] = time.monotonic() - start
            log.write(i, metrics)
    log.writer.close()


def utility(metrics):
    """Team return with extra reward for early and clean captures."""
    return (
        metrics["success"] * 0.55
        + metrics["safe"] * 1.45
        - 0.55 * metrics["first"] / 800
        + 0.06 * metrics["reward"]
        - 0.7 * (metrics["collision"] > 0)
        - 0.6 * metrics["nearest"]
    )


def validation_score(metrics):
    return (
        metrics["success"]
        + 2.0 * metrics["safe"]
        + 0.2 * metrics["capture"]
        - 0.2 * metrics["first"] / 800.0
        - 0.6 * (metrics["collision"] > 0)
    )


def optimize(checkpoint, cfg, folder):
    """Symmetric-policy perturbations share the same four randomized resets."""
    from . import flight, policy, task

    net, meta = read(checkpoint)
    log = Log(folder, dict(**meta, guidance=cfg))
    epochs, pairs = cfg["updates"], cfg["pairs"]
    key = jax.random.key(cfg["seed"])
    schedule = optax.cosine_decay_schedule(cfg["lr"], epochs, alpha=0.12)
    opt = optax.adam(schedule)
    theta = jnp.zeros(policy.DIM)
    state = opt.init(theta)

    def mix(scene, rng):
        n = scene.target.shape[0] // 4
        grid = task.random_cylinders(rng, scene)
        return jax.tree.map(lambda x, y: jnp.concatenate([x[:-n], y[-n:]]), scene, grid)

    @jax.jit
    def update(theta, state, key, sigma):
        a, b, c = jax.random.split(key, 3)
        eps = jax.random.normal(a, (pairs, policy.DIM))
        population = theta + sigma * jnp.concatenate([eps, -eps], 0)
        candidates = jnp.repeat(population, 4, axis=0)
        resets = mix(task.scenes(b, pairs * 4, 1.20), c)
        scene = jax.tree.map(lambda x: jnp.concatenate([x, x]), resets)
        metrics = flight.summary(flight.rollout(net, meta["tables"], candidates, scene))
        returns = utility(metrics).reshape(2, pairs, 4).mean(-1)
        diffs = returns[1] - returns[0]
        estimate = (diffs[:, None] * eps).mean(0) / (2 * sigma)
        change, state = opt.update(estimate, state)
        return optax.apply_updates(theta, change), state, returns.mean(), metrics["safe"].mean()

    @jax.jit
    def validate(theta):
        n = cfg["validation"]
        rng = jax.random.key(72001)
        scene = jax.tree.map(
            lambda x, y: jnp.concatenate([x, y]), task.scenes(rng, 4), task.scenes(rng, n - 4, 1.35)
        )
        scene = mix(scene, jax.random.key(72002))
        s = flight.summary(flight.rollout(net, meta["tables"], jnp.tile(theta, (n, 1)), scene))
        score = validation_score(s)
        return {
            "val/score": score[4 : 3 * n // 4].mean()
            + 0.1 * score[:4].mean()
            + 0.075 * score[3 * n // 4 :].mean(),
            "val/success": s["success"].mean(),
            "val/safe": s["safe"].mean(),
            "val/safe_nominal": s["safe"][:4].mean(),
            "val/safe_grid": s["safe"][3 * n // 4 :].mean(),
            "val/safe_jitter": s["safe"][4 : 3 * n // 4].mean(),
            "val/first": s["first"].mean(),
            "val/caught_fraction": s["capture"].mean(),
            "val/reward": s["reward"].mean(),
        }

    best = float("-inf")
    start = time.monotonic()
    for i in range(epochs + 1):
        metrics = {}
        if i:
            sigma = cfg["sigma"] * (1 - 0.75 * i / epochs)
            theta, state, score, safe = update(theta, state, jax.random.fold_in(key, i), sigma)
            if i % cfg["log_every"] == 0 or i == 1 or i == epochs:
                metrics.update(score=score, safe=safe, sigma=sigma, lr=schedule(i - 1))
        if i % cfg["validate_every"] == 0 or i == epochs:
            metrics.update(validate(theta))
            value = float(metrics["val/score"])
            if not np.isfinite(value):
                raise FloatingPointError(f"Nonfinite validation at {i}")
            if value > best:
                best = value
                log.checkpoint((net, theta), i, best)
        if metrics:
            metrics["wall_s"] = time.monotonic() - start
            log.write(i, metrics)
    log.writer.close()
