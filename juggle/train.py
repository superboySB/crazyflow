"""BPTT and validation on closed-loop, unrestarted ten-second flights."""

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

from .objective import loss
from .physics import model_params, setup
from .policy import init_policy
from .task import rollout

VALIDATION_SEED = 11111


def log(writer, step, values):
    items = [Summary.Value(tag=k, simple_value=float(v)) for k, v in values.items()]
    writer.add_event(Event(wall_time=time.time(), step=step, summary=Summary(value=items)))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save(path, weights, model, step):
    np.savez_compressed(
        path,
        step=step,
        model=json.dumps(model),
        **{
            f"layer_{i}_{name}": value
            for i, layer in enumerate(weights)
            for name, value in zip(("weight", "bias"), layer, strict=True)
        },
    )


def load(path):
    with np.load(path, allow_pickle=False) as data:
        net = tuple(
            tuple(jnp.asarray(data[f"layer_{i}_{name}"]) for name in ("weight", "bias"))
            for i in range(3)
        )
        return net, json.loads(data["model"].item()), int(data["step"])


def validation_metrics(records):
    full = ~records.terminated.any(axis=0)
    valid = records.true_hit.sum(axis=0)
    uncompensated = (records.true_hit & (records.contacts == 0)).any(axis=0)
    success = full & (valid >= 10) & ~uncompensated
    score = records.reward.sum(axis=0)
    return success.mean(), full.mean(), valid.mean(), score.mean()


def train(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    model = model_params(args.model_params, args.controller_params)
    p, c = setup(model)
    hyper = vars(args) | {
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "validation_seed": VALIDATION_SEED,
        "model": model,
    }
    write_json(out / "config.json", hyper)
    schedule = optax.cosine_decay_schedule(args.lr, args.iterations, alpha=0.03)
    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(schedule))
    weights = init_policy(jax.random.key(args.seed))
    optstate = optimizer.init(weights)

    @jax.jit
    def update(weights, state, key):
        (cost, errors), grad = jax.value_and_grad(loss, has_aux=True)(
            weights, key, args.batch_size, p, c
        )
        changes, state = optimizer.update(grad, state)
        return optax.apply_updates(weights, changes), state, cost, errors, optax.global_norm(grad)

    @jax.jit
    def validate(weights):
        records = rollout(
            weights, jax.random.key(VALIDATION_SEED), args.validation_size, p, c, "gust"
        )
        return validation_metrics(records)

    writer = EventFileWriter(str(out / "tensorboard"))
    best = -np.inf
    start = time.monotonic()
    history = []
    print("Training", out, hyper["device"], flush=True)
    try:
        for i in range(args.iterations + 1):
            if i:
                key = jax.random.fold_in(jax.random.key(args.seed + 1), i)
                weights, optstate, cost, errors, grad_norm = update(weights, optstate, key)
                if i == 1 or i % 10 == 0 or i == args.iterations:
                    if not np.isfinite(float(cost) + float(grad_norm)):
                        raise ArithmeticError(f"nonfinite gradient or loss at update {i}")
                    xy, normal, z, vz = np.asarray(errors)
                    log(
                        writer,
                        i,
                        {
                            "train/cost": cost,
                            "train/grad_norm": grad_norm,
                            "train/lr": schedule(i - 1),
                            "rmse/horizontal_m": xy,
                            "rmse/normal_xy": normal,
                            "rmse/height_m": z,
                            "rmse/vertical_mps": vz,
                        },
                    )
            if i % args.validate_every == 0 or i == args.iterations:
                success, full, hits, reward = map(float, validate(weights))
                quality = 50.0 * success + hits + reward / 1000.0
                metrics = dict(
                    success=success, full=full, hits=hits, reward=reward, quality=quality
                )
                log(writer, i, {"validation/" + k: v for k, v in metrics.items()})
                writer.flush()
                history.append(dict(step=i, **metrics))
                if quality > best:
                    best = quality
                    save(out / "best.npz", weights, model, i)
                print(
                    f"{i:5d}  {time.monotonic() - start:6.1f}s  "
                    f"success {success:.2%}  full {full:.2%}  hits {hits:.3f}  "
                    f"score {quality:.4f}  best {best:.4f}",
                    flush=True,
                )
        selection = {
            "best": max(history, key=lambda x: x["quality"]),
            "elapsed_seconds": time.monotonic() - start,
            "history": history,
        }
        write_json(out / "selection.json", selection)
    finally:
        writer.close()
