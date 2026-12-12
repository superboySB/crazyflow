"""Train a recurrent RGB controller by online DAgger from a frozen state policy."""

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import physics as ph
from . import policy as net
from . import task, vision

Params = dict[str, jax.Array]
# policy.visual_step can import this module while tracing a JIT. Store only
# NumPy constants here so no tracer from the first call escapes to later ones.
SCALE = np.asarray(net.LIMIT).copy()
SCALE[3] = 0.5
OFFSET = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32)
INPUT = vision.FEATURE_DIM + 6


def init(key: jax.Array, hidden: int = 96) -> Params:
    """Use a projected image+attitude input, one GRU and a proprioceptive skip."""
    p = {}
    shapes = [
        ("embed", INPUT, 128),
        ("gru", 128, hidden * 3),
        ("recurrent", hidden, hidden * 3),
        ("hidden", hidden, hidden),
        ("fuse", hidden + 6, 128),
        ("out", 128, 4),
    ]
    for k, (name, rows, cols) in zip(jax.random.split(key, len(shapes)), shapes, strict=True):
        scale = 0.06 if name == "out" else 1.0
        p[name + "_w"] = jax.random.normal(k, (rows, cols)) * (scale / np.sqrt(rows))
        p[name + "_b"] = jnp.zeros(cols)
    p["out_b"] = p["out_b"].at[3].set(jnp.arctanh((ph.HOVER - 0.5) * 2.0))
    p["log_std"] = jnp.array([-1.3, -1.3, -2.2, -1.3])
    return p


def empty_history(params: Params, batch: int) -> jax.Array:
    """Reset memory independently for each new episode."""
    return jnp.zeros((batch, params["recurrent_w"].shape[0]))


def _inputs(image: jax.Array, rp: jax.Array, prev: jax.Array) -> jax.Array:
    return jnp.concatenate((vision.features(image), rp * 3.0, (prev - ph.NEUTRAL) * 3.0), -1)


def _forward(p: Params, obs: jax.Array, h: jax.Array) -> tuple[jax.Array, jax.Array]:
    def linear(x: jax.Array, name: str) -> jax.Array:
        return x @ p[name + "_w"] + p[name + "_b"]

    r, z, n = jnp.split(linear(linear(obs, "embed"), "gru"), 3, axis=-1)
    rr, rz, rn = jnp.split(linear(h, "recurrent"), 3, axis=-1)
    keep = jax.nn.sigmoid(z + rz)
    proposal = jnp.tanh(n + jax.nn.sigmoid(r + rr) * rn)
    h = keep * h + (1.0 - keep) * proposal
    latent = jnp.concatenate((jax.nn.elu(linear(h, "hidden")), obs[..., -6:]), -1)
    mu = jnp.tanh(linear(jax.nn.elu(linear(latent, "fuse")), "out"))
    return mu, h


def step(
    params: Params, image: jax.Array, rp: jax.Array, prev: jax.Array, history: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Act on raw RGB, roll/pitch and the most recently executed command."""
    mu, history = _forward(params, _inputs(image, rp, prev), history)
    return OFFSET + SCALE * mu, history


def weights(x: jax.Array) -> jax.Array:
    """Emphasize the penultimate approach and the aperture, only in training."""
    # This gate is 1.5 m from the start. Distances refer to the moving
    # vehicle relative to the gate and include the end of the transit.
    distance = jnp.abs(x[..., 0])
    return jnp.where(
        distance < 0.18, 6.0, jnp.where(distance < 0.5, 4.5, jnp.where(distance < 1.0, 3.0, 1.0))
    )


def collect(
    p: Params,
    teacher: tuple,
    scene: task.Scene,
    key: jax.Array,
    beta: jax.Array,
    noise: float,
    augment: bool,
) -> tuple:
    """Relabel student-visited states and retain just this batch of sequences."""
    batch = scene.initial.shape[0]
    choice, gaussian = jax.random.split(key)
    expert_mask = jax.random.uniform(choice, (task.N, batch, 1)) < beta
    jitter = noise * jax.random.normal(gaussian, (task.N, batch, 4))
    jitter *= jnp.array([1.0, 1.0, 0.15, 0.7])

    def body(carry: tuple, t: jax.Array) -> tuple:
        x, prev, h = carry
        rgb = vision.render(
            x[:, :3], ph.rotation(x), scene.roll, scene.half, scene.sensor_keys[t], augment=augment
        )
        obs = _inputs(rgb, ph.angles(x), prev)
        mu, h = _forward(p, obs, h)
        state, base = net.observation(x, prev, scene.ref[t], scene.ff[t], scene.roll, t)
        label = net.command(base, net.mlp(teacher, state))
        proposal = OFFSET + SCALE * jnp.clip(mu + jitter[t], -1.0, 1.0)
        u = jnp.where(expert_mask[t], label, proposal)
        y, _ = ph.step(x, prev, u, scene.disturbances[t])
        return (y, u, h), (obs, (label - OFFSET) / SCALE, weights(y))

    initial = scene.initial, jnp.broadcast_to(ph.NEUTRAL, (batch, 4)), empty_history(p, batch)
    data = jax.lax.scan(body, initial, jnp.arange(task.N))[1]
    return jax.tree.map(jax.lax.stop_gradient, data)


def objective(p: Params, data: tuple) -> tuple[jax.Array, jax.Array]:
    """Position-weighted diagonal Gaussian NLL of the expert action sequence."""
    observations, target, w = data

    def body(h: jax.Array, obs: jax.Array) -> tuple:
        mu, h = _forward(p, obs, h)
        return h, mu

    _, mu = jax.lax.scan(body, empty_history(p, observations.shape[1]), observations)
    log_std = jnp.clip(p["log_std"], -3.0, 0.5)
    error = mu - target
    nll = 0.5 * (error * jnp.exp(-log_std)) ** 2 + log_std + 0.5 * jnp.log(2.0 * jnp.pi)
    return (w * nll.sum(-1)).sum() / w.sum(), jnp.abs(error).mean()


def make_update(
    args: argparse.Namespace, teacher: tuple, tx: optax.GradientTransformation
) -> Callable:
    """One on-policy collection followed by shuffled full-sequence updates."""

    def update(p: Params, opt: tuple, key: jax.Array, index: jax.Array) -> tuple:
        scene_key, height_key, collect_key, order_key = jax.random.split(key, 4)
        height = (
            jax.random.uniform(height_key, (args.batch,), minval=0.08, maxval=0.13)
            if args.augment
            else 0.11
        )
        s = task.sample(scene_key, args.batch, domain=args.domain, height=height)
        beta = args.decay**index
        data = collect(p, teacher, s, collect_key, beta, args.noise, args.augment)
        order = jax.vmap(lambda k: jax.random.permutation(k, args.batch))(
            jax.random.split(order_key, args.epochs)
        ).reshape(-1, args.batch // args.minibatches)

        def body(carry: tuple, ids: jax.Array) -> tuple:
            params, state = carry
            mini = jax.tree.map(lambda x: x[:, ids], data)
            (loss, mae), grad = jax.value_and_grad(objective, has_aux=True)(params, mini)
            delta, state = tx.update(grad, state, params)
            return (optax.apply_updates(params, delta), state), jnp.array(
                [loss, mae, optax.global_norm(grad)]
            )

        (p, opt), metrics = jax.lax.scan(body, (p, opt), order)
        return p, opt, jnp.concatenate((metrics.mean(0), jnp.reshape(beta, (1,))))

    return jax.jit(update)


def train(args: argparse.Namespace) -> None:
    """Train, validate student-only control, and export policy and learning curves."""
    from .rgb_train import FIELDS, VALID_SEED, validation
    from .tb import log_record

    kind, teacher = net.load_policy(args.teacher)
    if kind != "state":
        raise ValueError("DAgger requires a state teacher")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "device": jax.devices()[0].device_kind,
        "jax": jax.__version__,
        "teacher_sha256": hashlib.sha256(Path(args.teacher).read_bytes()).hexdigest(),
        "method": "dagger",
        "obs": "rgb",
        "validation_seed": VALID_SEED,
        "box_half_m": task.BOX.tolist(),
        "update_names": ["nll", "action_mae", "grad_norm", "teacher_probability"],
    }
    print(json.dumps(config))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    start = time.monotonic()
    key, initial = jax.random.split(jax.random.key(args.seed))
    p = init(initial, args.hidden)
    updates = args.steps * args.epochs * args.minibatches
    lr = optax.cosine_decay_schedule(args.lr, updates, 0.1)
    tx = optax.chain(optax.clip_by_global_norm(3.0), optax.adamw(lr))
    opt = tx.init(p)
    advance = make_update(args, teacher, tx)
    validate = jax.jit(lambda params: validation(params, args.val_batch))
    best = -np.inf
    metrics = []
    names = FIELDS
    for i in range(args.steps + 1):
        if i:
            p, opt, metrics = advance(p, opt, jax.random.fold_in(key, i), jnp.asarray(i - 1))
        if i % args.interval == 0 or i == args.steps:
            values = np.asarray(validate(p))
            if not np.isfinite(values).all() or not np.isfinite(np.asarray(metrics)).all():
                raise FloatingPointError("Non-finite validation or DAgger update")
            record = dict(zip(names, values.tolist(), strict=True))
            record.update(
                step=i,
                samples=i * task.N * args.batch,
                seconds=round(time.monotonic() - start, 3),
                update=np.asarray(metrics).tolist(),
            )
            score = float(values[:4] @ np.array([0.4, 0.2, 0.2, 0.2]))
            record["score"] = score
            print(json.dumps(record))
            with (out / "curve.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            log_record(out, record, config)
            net.save(out / "last.npz", "rgb", p)
            if score > best:
                best = score
                (out / "best.json").write_text(json.dumps(record, indent=2) + "\n")
                net.save(out / "best.npz", "rgb", p)


def main() -> None:
    """Parse the single-device DAgger experiment configuration."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--teacher", default="assets/policies/refine.npz")
    cli.add_argument("--output", required=True)
    cli.add_argument("--batch", type=int, default=512)
    cli.add_argument("--hidden", type=int, default=96)
    cli.add_argument("--val-batch", type=int, default=1024)
    cli.add_argument("--interval", type=int, default=64)
    cli.add_argument("--steps", type=int, default=512)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--lr", type=float, default=0.0004)
    cli.add_argument("--decay", type=float, default=0.90)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--minibatches", type=int, default=4)
    cli.add_argument("--noise", type=float, default=0.04)
    cli.add_argument("--domain", type=float, default=1.0)
    cli.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    args = cli.parse_args()
    if (
        min(
            args.steps,
            args.epochs,
            args.minibatches,
            args.batch,
            args.hidden,
            args.interval,
            args.val_batch,
            args.lr,
        )
        <= 0
    ):
        cli.error("positive training settings required")
    if (
        args.batch % args.minibatches
        or args.noise < 0
        or args.domain < 0
        or not 0 <= args.decay <= 1
    ):
        cli.error("batch must be divisible by minibatches; noise/domain >= 0; decay in [0,1]")
    train(args)


if __name__ == "__main__":
    main()
