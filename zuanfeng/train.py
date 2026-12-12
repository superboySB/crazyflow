"""Train one JAX policy on a single device."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import physics as ph
from . import policy as net
from . import task
from .rollout import rollout
from .tb import log_record


def optimizer(lr, steps):
    return optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(lr, steps, 0.08))
    )


def update(tx, params, state, grad):
    delta, state = tx.update(grad, state, params)
    return optax.apply_updates(params, delta), state


def make_bptt(args, actor, kind):
    tx = optimizer(args.lr, args.steps)
    teacher = net.load_policy(args.teacher)[1] if args.teacher else None

    def train(carry, key):
        params, opt = carry
        height = 0.11
        if args.augment:
            key, k = jax.random.split(key)
            height = jax.random.uniform(k, (args.batch,), minval=0.08, maxval=0.13)
        s = task.sample(key, args.batch, domain=args.domain, height=height)

        def loss(p):
            path = rollout(p, s, kind, augment=args.augment)
            objective = path.cost.mean()
            if args.focus:
                # Time-independent passage penalty at all physics ticks. Stop
                # gradients through weights to avoid rewarding slower flight.
                x = path.ticks.reshape((-1, args.batch, 17))
                w = jax.lax.stop_gradient(jax.nn.softmax(-0.5 * (x[..., 0] / 0.055) ** 2, axis=0))
                local = (task.frame(s.roll) @ x[..., :3, None])[..., 0]
                attitude = ph.angles(x)
                tilt = (attitude[..., 0] - s.roll) ** 2 + attitude[..., 1] ** 2
                penalty = 500 * local[..., 2] ** 2 + 5 * local[..., 1] ** 2 + 0.8 * tilt
                objective += args.focus * (w * penalty).sum(0).mean()
            if args.clearance:
                # Minimize the worst penetration of a virtual 8 cm opening,
                # leaving 6 mm reserve. Use a soft maximum for stable gradients.
                x = path.ticks.reshape((-1, args.batch, 17))
                hit, margin = task.geometry(x, s.roll, jnp.array([0.20, 0.04]))
                deficit = jnp.where(hit, 0.006 - margin, -1.0)
                weight = jax.lax.stop_gradient(jax.nn.softmax(deficit / 0.002, axis=0))
                violation = 0.003 * jax.nn.softplus(deficit / 0.003)
                objective += args.clearance * (weight * (violation / 0.02) ** 2).sum(0).mean()
            if teacher is not None:
                obs, base = net.observation(
                    path.state, path.prev, s.ref[:-1], s.ff, s.roll, jnp.arange(task.N)[:, None]
                )
                desired = net.command(base, net.mlp(teacher, obs))
                # A neutral-centred student cannot attain every FF+PD teacher
                # action. Project labels to the student's physical action box.
                desired = jnp.clip(desired, ph.NEUTRAL - net.SCALE, ph.NEUTRAL + net.SCALE)
                imitation = ((path.action - jax.lax.stop_gradient(desired)) / net.SCALE) ** 2
                objective += args.distill * imitation.mean()
            return objective

        value, g = jax.value_and_grad(loss)(params)
        return update(tx, params, opt, g), jnp.array([value, optax.global_norm(g)])

    return (actor, tx.init(actor)), train


def metrics(params, key, kind, batch):
    s = task.sample(key, batch)
    path = rollout(params, s, kind)
    info = task.assess(path.ticks, s)
    return jnp.array([info["success"].mean(), info["collision"].mean(), path.cost.mean()])


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    backend = jax.devices()[0]
    config = {
        **vars(args),
        "device": backend.device_kind,
        "jax": jax.__version__,
        "validation_domain": 1.0,
        "box_half_m": task.BOX.tolist(),
    }
    print(json.dumps(config))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    t0 = time.monotonic()
    init, key = jax.random.split(jax.random.key(args.seed))
    kind = args.obs
    dim = net.STATE_DIM if kind == "state" else net.RGB_DIM
    actor = net.init(init, [dim, args.width, args.width, 4])
    if args.init:
        loaded, actor = net.load_policy(args.init)
        if kind != loaded:
            raise ValueError("initial policy observation mismatch")
    if args.method == "bptt":
        carry, train = make_bptt(args, actor, kind)
    elif args.method == "ppo":
        from .ppo import make_ppo

        carry, train = make_ppo(args, actor, kind)
    else:
        from .world import make_world

        carry, train = make_world(args, actor)
    train_step = jax.jit(train)
    validate = jax.jit(lambda p: metrics(p, jax.random.key(40001), kind, args.val_batch))
    best = (-1.0, -np.inf)
    values = None
    for i in range(args.steps + 1):
        if i:
            carry, values = train_step(carry, jax.random.fold_in(key, i))
        if i % args.interval == 0 or i == args.steps:
            success, collision, cost = map(float, validate(carry[0]))
            record = dict(
                step=i,
                success=success,
                collision=collision,
                cost=cost,
                seconds=round(time.monotonic() - t0, 3),
                samples=i * args.batch * task.N,
                update=np.asarray(values).tolist() if i else [],
            )
            print(json.dumps(record))
            if not np.isfinite(cost) or not np.isfinite(record["update"]).all():
                raise ArithmeticError("Non-finite training result")
            with (out / "curve.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            log_record(out, record, config)
            if (success, -cost) > best:
                best = (success, -cost)
                net.save(out / "best.npz", kind, carry[0])
                (out / "best.json").write_text(json.dumps(record, indent=2) + "\n")
            net.save(out / "last.npz", kind, carry[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=["bptt", "ppo", "supermimic", "supertrack"], required=True
    )
    parser.add_argument("--obs", choices=["state", "rgb"], default="state")
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--interval", type=int, default=64)
    parser.add_argument("--val-batch", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output", required=True)
    parser.add_argument("--init")
    parser.add_argument("--teacher")
    parser.add_argument("--distill", type=float, default=0.6)
    parser.add_argument("--domain", type=float, default=1.0)
    parser.add_argument("--focus", type=float, default=0.0)
    parser.add_argument("--clearance", type=float, default=0.0)
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    if args.augment and (args.obs != "rgb" or args.method != "bptt"):
        parser.error("optics augmentation requires --obs rgb --method bptt")
    if (
        args.focus < 0
        or args.clearance < 0
        or args.domain < 0
        or (args.method != "bptt" and (args.focus or args.clearance or args.domain != 1.0))
    ):
        parser.error("domain and focus overrides require BPTT and nonnegative values")
    if args.teacher and (
        args.obs != "rgb" or args.method != "bptt" or net.load_policy(args.teacher)[0] != "state"
    ):
        parser.error("distillation requires a state teacher and --obs rgb --method bptt")
    if args.obs == "rgb" and args.method.startswith("super"):
        parser.error("learned dynamics methods require state input")
    if min(args.steps, args.interval, args.val_batch, args.batch, args.width, args.lr) <= 0:
        parser.error("positive training parameters required")
    run(args)


if __name__ == "__main__":
    main()
