"""Train all YOPO-Simple layers in JAX, with device-resident depth and ESDF."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import model, planner, world
from .collect import read_shard


def dataset(path):
    meta = json.loads((path / "collection.json").read_text())
    if meta["maps"] < 2:
        raise ValueError("Collect at least two maps. The last map is held out.")
    shards = []
    for index in range(meta["maps"]):
        shard = read_shard(path / f"forest-{index:03d}.npz", meta["frames"])
        shards.append(jax.device_put(shard))
    return meta, tuple(jnp.stack(items) for items in zip(*shards))


def launch_samples(obs, rot, key, fraction):
    """Include stationary and low-speed starts, retaining the camera tilt and YOPO costs."""
    count = int(obs.shape[0] * fraction)
    if not count:
        return obs
    # Two equal subgroups. Hover facing a distant level goal, or begin moving
    # with a random goal and reduced initial speed and acceleration.
    hover = count // 2
    forward = rot[:hover, :, 0].at[:, 2].set(0.0)
    forward /= jnp.maximum(1e-6, jnp.linalg.norm(forward, axis=-1, keepdims=True))
    goal = jnp.einsum("bi,bij->bj", forward, rot[:hover]) * planner.GOAL_LENGTH
    obs = obs.at[:hover, :6].set(0.0).at[:hover, 6:].set(goal)
    scale = jax.random.uniform(key, (count - hover, 1), minval=0.05, maxval=0.45)
    return obs.at[hover:count, :6].multiply(scale)


def loops(cfg, optimizer):
    batch = cfg["batch_size"]

    def objective(params, stats, data, key, training):
        depth, pos, rot, fields = data
        map_key, index_key, state_key = jax.random.split(key, 3)
        ids = (
            jax.random.randint(map_key, (batch,), 0, depth.shape[0] - 1)
            if training
            else jnp.full((batch,), depth.shape[0] - 1, jnp.int32)
        )
        idx = jax.random.randint(index_key, (batch,), 0, depth.shape[1])
        pos, rot = pos[ids, idx], rot[ids, idx]
        image = depth[ids, idx, :, :, None].astype(jnp.float32) / 65535.0
        obs = planner.sample_obs(state_key, rot)
        if training and cfg.get("launch_fraction", 0):
            obs = launch_samples(obs, rot, jax.random.fold_in(key, 11), cfg["launch_fraction"])
        pred, new_stats = model.apply(params, stats, image, planner.prepare_input(obs), training)
        value, metrics = planner.loss(
            pred, pos, rot, obs, lambda p: world.query_esdf(fields, ids, p), cfg["perp_weight"]
        )
        return value, (metrics, new_stats)

    @partial(jax.jit, donate_argnums=(0,))
    def update(state, data):
        def step(carry, _):
            params, stats, opt_state, key = carry
            key, subkey = jax.random.split(key)
            (_, (metrics, stats)), grads = jax.value_and_grad(objective, has_aux=True)(
                params, stats, data, subkey, True
            )
            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)
            metrics["grad_norm"] = optax.global_norm(grads)
            return (params, stats, opt_state, key), metrics

        state, metrics = jax.lax.scan(step, state, None, length=cfg["log_every"])
        return state, jax.tree.map(jnp.mean, metrics)

    @jax.jit
    def validate(params, stats, data):
        # Fix the validation views and state draws across all checkpoints.
        keys = jax.random.split(jax.random.key(cfg["seed"] + 1), max(1, 1024 // batch))
        metrics = jax.lax.map(lambda k: objective(params, stats, data, k, False)[1][0], keys)
        return jax.tree.map(jnp.mean, metrics)

    return update, validate


def train(args):
    cfg = yaml.safe_load(args.config.read_text())
    for name, value in vars(args).items():
        if name in cfg and value is not None:
            cfg[name] = value
    for name in ("updates", "batch_size", "log_every", "validate_every", "save_every"):
        if cfg[name] < 1:
            raise ValueError(f"{name} must be positive")
    if any(cfg[k] % cfg["log_every"] for k in ("updates", "validate_every", "save_every")):
        raise ValueError("updates, validate_every and save_every must be multiples of log_every")
    if not (0 < cfg["learning_rate"] < np.inf and 0 <= cfg["perp_weight"] < np.inf):
        raise ValueError("learning_rate must be positive, perp_weight must be nonnegative")
    if not 0 <= cfg.get("launch_fraction", 0) <= 1:
        raise ValueError("launch_fraction must be between zero and one")
    start = time.monotonic()
    meta, data = dataset(args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(
        config=cfg,
        collection=meta,
        initial=str(args.initial) if args.initial else "random",
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        optax=optax.__version__,
    )
    print(record)
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    key, init_key = jax.random.split(jax.random.key(cfg["seed"]))
    params, stats = model.load(args.initial) if args.initial else model.init(init_key)
    optimizer = optax.adamw(cfg["learning_rate"], weight_decay=0.01)
    state = (params, stats, optimizer.init(params), key)
    update, validate = loops(cfg, optimizer)
    writer = EventFileWriter(str(args.output / "tensorboard"), flush_secs=5)

    def report(step, name, metrics):
        values = {key: float(v) for key, v in metrics.items()}
        if not np.isfinite(list(values.values())).all():
            raise FloatingPointError(f"{name} at {step}: {values}")
        elapsed = time.monotonic() - start
        print(
            f"{elapsed:8.1f}s {step:6d} {name}", " ".join(f"{k}={v:.5f}" for k, v in values.items())
        )
        summary = Summary(
            value=[Summary.Value(tag=f"{name}/{k}", simple_value=v) for k, v in values.items()]
        )
        writer.add_event(Event(wall_time=time.time(), step=step, summary=summary))
        with (args.output / "metrics.jsonl").open("a") as f:
            print(json.dumps(dict(step=step, elapsed=elapsed, split=name, **values)), file=f)

    try:
        report(0, "Eval", validate(*state[:2], data))
        for step in range(cfg["log_every"], cfg["updates"] + 1, cfg["log_every"]):
            state, metrics = update(state, data)
            report(step, "Train", metrics)
            if step % cfg["validate_every"] == 0 or step == cfg["updates"]:
                report(step, "Eval", validate(*state[:2], data))
            if step % cfg["save_every"] == 0 or step == cfg["updates"]:
                writer.flush()
                model.save(args.output / f"step-{step}.npz", *state[:2])
        for suffix in ("npz", "pth"):
            model.save(args.output / f"policy.{suffix}", *state[:2])
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/yopo.yaml"))
    parser.add_argument("--data", type=Path, default=Path("outputs/yopo-data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    for name in ("updates", "batch-size", "log-every", "validate-every", "save-every", "seed"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--perp-weight", type=float)
    train(parser.parse_args())
