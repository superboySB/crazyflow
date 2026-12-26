"""Distill simulated demonstrations into a standalone 58-input policy, then unroll it."""

import argparse
import hashlib
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import amp, direct, flight, policy, scenes
from . import physics as ph


def examples(args):
    s = scenes.batch(
        args.style,
        args.seed,
        args.pool * (3 if args.style == "orbit" else 1),
        8,
        training=True,
        stress=args.stress,
    )
    if args.style == "orbit":
        # One direction per actor. No direction command is available at deployment.
        first, second = (s.target - s.ref[:, :, :3])[[0, 50]]
        ids = np.flatnonzero(first[:, 0] * second[:, 1] > first[:, 1] * second[:, 0])[: args.pool]
        if len(ids) != args.pool:
            raise ValueError("too few counterclockwise examples, increase --pool")
        s = scenes.Scene(
            s.ref[:, ids], s.target[:, ids], s.obstacles[ids], s.initial[ids], s.domain[ids]
        )
    x, u, gap = flight.fly(policy.load(args.teacher), s)
    if (gap <= 0).any():
        raise ValueError("teacher demonstration contains a contact")
    rel = s.target - x[:, :, :3]
    h = rel[jnp.maximum(jnp.arange(len(x))[:, None] - jnp.arange(4), 0)].transpose(0, 2, 1, 3)
    prev = jnp.concatenate([jnp.broadcast_to(ph.HOVER, (1, args.pool, 4)), u[:-1]])
    return x, u, h, prev, jnp.asarray(s.target), jnp.asarray(s.domain)


def imitate(p, demos, args):
    x, u, h, prev, *_ = demos
    opt = optax.adam(optax.cosine_decay_schedule(0.002, args.fit, alpha=0.1))

    def loss(p, key):
        kt, ki = jax.random.split(key)
        t = jax.random.randint(kt, (2048,), 0, len(x) - 1)
        i = jax.random.randint(ki, t.shape, 0, args.pool)
        z = direct.observe(x[t, i], prev[t, i], h[t, i], jnp.zeros((len(t), 0, 3)), args.mode)
        mu, _ = amp.actor(p, direct.encode(z, args.mode))
        return jnp.mean((mu - (u[t, i] - ph.HOVER) / direct.SCALE) ** 2)

    def body(state, k):
        p, a = state
        mse, g = jax.value_and_grad(loss)(p, k)
        updates, a = opt.update(g, a, p)
        return (optax.apply_updates(p, updates), a), mse

    (p, _), losses = jax.lax.scan(
        body, (p, opt.init(p)), jax.random.split(jax.random.key(args.seed + 1), args.fit)
    )
    return p, losses[-100:].mean()


def rollout(p, demos, key, args):
    x, u, h, prev, target, domain = demos
    ki, kt, k0 = jax.random.split(key, 3)
    ids = jax.random.randint(ki, (args.batch,), 0, args.pool)
    start = jax.random.randint(kt, ids.shape, 0, len(x) - args.horizon)
    start = jnp.where(jax.random.uniform(k0, ids.shape) < 0.55, 0, start)
    if args.refine:
        start = jnp.zeros_like(start)
    state = x[start, ids], prev[start, ids], h[start, ids]
    obs = jnp.empty((args.batch, 0, 3))

    def body(carry, t):
        state, previous, history = carry
        z = direct.observe(state, previous, history, obs, args.mode)
        cmd = direct.action(p, z, args.mode)
        y, _ = ph.step(state, cmd, domain[ids])
        desired = x[t + 1, ids]
        rel = target[t + 1, ids] - y[:, :3]

        def sq(x):
            return (x * x).sum(-1)

        position = sq(y[:, :3] - desired[:, :3])
        attitude = 1.0 - (y[:, 3:7] * desired[:, 3:7]).sum(-1) ** 2
        velocity = sq(y[:, 7:10] - desired[:, 7:10])
        angular = sq(y[:, 10:13] - desired[:, 10:13])
        action = sq((cmd - u[t, ids]) / direct.SCALE)
        cost = 12 * position + 4 * attitude + 0.9 * velocity + 0.02 * angular + 0.2 * action
        stats = jnp.stack(
            [jnp.log1p(jnp.maximum(cost, 0.0)), position, attitude, velocity, angular, action], 1
        )
        return (y, cmd, direct.shift(history, rel)), stats.mean(0)

    final, stats = jax.lax.scan(body, state, start + jnp.arange(args.horizon)[:, None])
    metrics = stats.mean(0)
    if args.refine:
        # A small phase lag can leave the aircraft pitched forward at the cut.
        # Penalize loss of attitude closure directly over the entire maneuver.
        end = final[0]
        initial = state[0]
        closure = 1.0 - (initial[:, 3:7] * end[:, 3:7]).sum(-1) ** 2
        recovery = ((end[:, 7:10] - initial[:, 7:10]) ** 2).sum(-1)
        loss = metrics[0] + (15.0 * closure + 0.15 * recovery).mean()
        return loss, metrics.at[0].set(loss)
    return metrics[0], metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--style", choices=scenes.STYLES[1:], required=True)
    ap.add_argument("--teacher", type=Path, default=Path("assets/models/base61/actor.npz"))
    ap.add_argument("--seed", type=int, default=811)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--stress", type=float, default=1.25)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--fit", type=int, default=6000)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--interval", type=int, default=200)
    ap.add_argument("--lr", type=float, default=8.0e-5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--refine", type=Path, help="fine-tune 2 s attitude closure from this actor")
    args = ap.parse_args()
    if (
        min(args.steps, args.horizon, args.interval, args.pool, args.batch) < 1
        or not np.isfinite(args.lr)
        or args.lr <= 0
    ):
        ap.error("use positive dimensions, update counts and learning rate")
    if args.horizon > 400 or (not args.refine and args.fit < 1):
        ap.error("style training requires horizon <= 400 and positive --fit")
    if args.refine:
        if args.style not in scenes.ACRO or args.horizon != 100:
            ap.error("refine requires acrobatics and 100 frames")
        args.refine_sha256 = hashlib.sha256(args.refine.read_bytes()).hexdigest()
    args.mode = "body"
    args.teacher_sha256 = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    cfg = direct.setup(args, ["loss", "position", "attitude", "velocity", "omega", "action"])
    demos = examples(args)
    if args.refine:
        p, mode, style = direct.load(args.refine)
        if mode != args.mode or style != args.style:
            ap.error("checkpoint mismatch")
        metrics = {}
    else:
        p = amp.init(jax.random.key(args.seed), direct.DIMS, 0.2)
        p, mse = jax.jit(lambda p, d: imitate(p, d, args))(p, demos)
        print(f"supervised MSE {float(mse):.6f}", flush=True)
        direct.save(args.out / "fit.npz", p, args.mode, args.style, 0)
        metrics = dict(supervised_mse=float(mse))
    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.1)),
    )
    a = opt.init(p)

    @jax.jit
    def update(p, a, demos, key):
        (_, stats), g = jax.value_and_grad(rollout, has_aux=True)(p, demos, key, args)
        delta, a = opt.update(g, a, p)
        return optax.apply_updates(p, delta), a, stats

    start = time.monotonic()
    key = jax.random.key(args.seed + 2)
    rows = []
    for step in range(1, args.steps + 1):
        p, a, stats = update(p, a, demos, jax.random.fold_in(key, step))
        rows.append(stats)
        if step % args.interval == 0 or step == args.steps:
            direct.report(cfg, step, time.monotonic() - start, rows, **metrics)
            direct.save(args.out / "actor.npz", p, args.mode, args.style, step)


if __name__ == "__main__":
    main()
