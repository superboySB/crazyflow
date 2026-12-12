"""Paired adaptation to missing depth patches, keeping the entire planner head fixed."""

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from jax import Array

from crazyflow.yopo import model, planner, train, world

Student = tuple[model.Weights, tuple[Array, Array]]
State = tuple[Student, optax.OptState, Array]
Data = tuple[Array, Array, Array, Array]
Metrics = dict[str, Array]

SOURCE = Path("assets/yopo/jax/policy.npz")
BATCH = 8
MASK_RATE = 0.25
PATCH = 16
LR = 1e-5
LAMBDA = 0.5


def mask_depth(x: Array, key: Array) -> tuple[Array, Array]:
    """Blank complete patches and report occlusion per output cell."""
    missing = jax.random.bernoulli(key, MASK_RATE, (len(x), 96 // PATCH, 160 // PATCH))
    full = missing.repeat(PATCH, axis=1).repeat(PATCH, axis=2)
    hidden = missing.reshape(len(x), 3, 32 // PATCH, 5, 32 // PATCH).mean((2, 4))
    return jnp.where(full, 1.0, x), hidden


def normalise(z: Array) -> Array:
    """Apply per-token LayerNorm without affine parameters."""
    return (z - z.mean(-1, keepdims=True)) * jax.lax.rsqrt(z.var(-1, keepdims=True) + 1e-5)


def objective(
    student: Student, teacher: model.State, data: Data, key: Array, weight: Array
) -> tuple[Array, Metrics]:
    """Combine frozen-head YOPO costs with clean-view prediction from partial depth."""
    params, (w1, w2) = student
    fixed, stats = teacher
    depth, pos, rot, fields = data
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    ids = jax.random.randint(k1, (BATCH,), 0, len(depth) - 1)
    idx = jax.random.randint(k2, (BATCH,), 0, depth.shape[1])
    pos, rot = pos[ids, idx], rot[ids, idx]
    clean = depth[ids, idx].astype(jnp.float32) / 65535.0
    image, hidden = mask_depth(clean, k3)
    obs = train.launch_samples(planner.sample_obs(k4, rot), rot, k5, 0.25)
    z, _ = model.backbone(params, stats, image[..., None])
    pred = model.head(fixed, z, planner.prepare_input(obs))
    task, metrics = planner.loss(
        pred, pos, rot, obs, lambda p: world.query_esdf(fields, ids, p), 0.35
    )

    # Each token predicts the frozen clean embedding of its 32x32 cell.
    target, _ = model.backbone(fixed, stats, clean[..., None])
    context = normalise(z)
    delta = jax.nn.gelu(jnp.concatenate((context, hidden[..., None]), -1) @ w1) @ w2
    error = context + delta - jax.lax.stop_gradient(normalise(target))
    jepa = (jnp.mean(error**2, axis=-1) * hidden).sum() / jnp.maximum(1.0, hidden.sum())
    return task + weight * jepa, dict(task=task, jepa=jepa, **metrics)


def train_loop() -> tuple[Callable, Callable]:
    """Compile the same optimizer and objective for both scalar loss weights."""
    optimizer = optax.adamw(LR, weight_decay=0.01)

    @partial(jax.jit, donate_argnums=(0,))
    def update(
        state: State, teacher: model.State, data: Data, weight: Array
    ) -> tuple[State, Metrics]:
        def step(carry: State, _: None) -> tuple[State, Metrics]:
            student, opt_state, key = carry
            key, subkey = jax.random.split(key)
            (_, metrics), grads = jax.value_and_grad(objective, has_aux=True)(
                student, teacher, data, subkey, weight
            )
            updates, opt_state = optimizer.update(grads, opt_state, student)
            return (optax.apply_updates(student, updates), opt_state, key), metrics

        state, metrics = jax.lax.scan(step, state, None, length=32)
        return state, jax.tree.map(jnp.mean, metrics)

    def initial(teacher: model.State, seed: int) -> State:
        key, subkey = jax.random.split(jax.random.key(seed))
        predict = (jax.random.normal(subkey, (65, 64)) / 8.0, jnp.zeros((64, 64)))
        encoder = {k: x.copy() for k, x in teacher[0].items() if k.startswith("image_backbone.")}
        student = encoder, predict
        return student, optimizer.init(student), key

    return initial, update


def main() -> None:
    """Save every final student in the original YOPO deployment format."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/jepa-data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/jepa-adapt"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[3072, 3073, 3074])
    parser.add_argument("--steps", type=int, default=256)
    args = parser.parse_args()
    if args.steps < 1 or args.steps % 32:
        parser.error("steps must be a positive multiple of 32")
    meta, data = train.dataset(args.data)
    teacher = model.load(SOURCE)
    initial, update = train_loop()
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(
        collection=meta,
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        optax=optax.__version__,
        seeds=args.seeds,
        steps=args.steps,
        batch=BATCH,
        mask_rate=MASK_RATE,
        patch=PATCH,
        learning_rate=LR,
        jepa_weight=LAMBDA,
    )
    print(record)
    (args.output / "config.json").write_text(json.dumps(record, indent=2) + "\n")
    start = time.monotonic()
    with (args.output / "training.jsonl").open("w") as f:
        for seed in args.seeds:
            for method, weight in [("task", 0.0), ("jepa", LAMBDA)]:
                state = initial(teacher, seed)
                for step in range(32, args.steps + 1, 32):
                    state, metrics = update(state, teacher, data, jnp.float32(weight))
                    metrics = {k: float(v) for k, v in metrics.items()}
                    print(seed, method, step, round(time.monotonic() - start, 2), metrics)
                    print(
                        json.dumps(
                            dict(seed=seed, method=method, step=step, **metrics), allow_nan=False
                        ),
                        file=f,
                        flush=True,
                    )
                params = {**teacher[0], **state[0][0]}
                model.save(args.output / f"{method}-{seed}.npz", params, teacher[1])
                del state, params


if __name__ == "__main__":
    main()
