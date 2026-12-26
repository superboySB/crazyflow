"""Truncated closed-loop optimization on Crazyflow, for initializing a direct CTBR policy."""

import argparse
import hashlib
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import amp, direct, flight, paper_scenes
from . import physics as ph


def warm_start(key):
    """Fit local stabilizing gains on synthetic inputs. No controller remains at inference."""
    p = amp.init(key, direct.DIMS, 0.01)
    opt = optax.adam(0.002)

    def loss(p, key):
        z = jax.random.normal(key, (2048, 58))
        tilt = z[:, :2] * 0.26
        attitude = jnp.concatenate(
            [
                2 * tilt,
                -0.5 * (tilt**2).sum(1, keepdims=True),
                -tilt,
                1 - 0.5 * (tilt**2).sum(1, keepdims=True),
            ],
            -1,
        )
        v = z[:, 6:9] * jnp.array([2.0, 2.0, 0.4])
        r = z[:, 16:19] * jnp.array([0.55, 0.37, 0.17])
        dv = z[:, 19:22] * jnp.array([1.2, 1.2, 0.4])
        cone = z[:, 28:] * 0.13
        inputs = jnp.concatenate(
            [attitude, v / 5, z[:, 9:16] * 0.17, r, dv / 4, dv / 4, dv / 4, cone], 1
        )
        a = (
            r * jnp.array([6.0, 6.0, 14.0])
            + dv * jnp.array([4.0, 4.0, 0.0])
            + v * jnp.array([0.51, 0.51, -5.0])
        )
        rates = 9 * (a[:, :2] / 9.81 - tilt)
        teacher = jnp.stack([a[:, 2] + 0.6, -rates[:, 1], rates[:, 0], 3 * r[:, 1]], -1)
        mu, _ = amp.actor(p, inputs)
        return jnp.mean((mu - jnp.clip(teacher / direct.SCALE, -2.3, 2.3)) ** 2)

    def step(state, k):
        p, a = state
        g = jax.grad(loss)(p, k)
        updates, a = opt.update(g, a, p)
        return (optax.apply_updates(p, updates), a), None

    return jax.lax.scan(step, (p, opt.init(p)), jax.random.split(jax.random.fold_in(key, 1), 800))[
        0
    ][0]


def norm2(x):
    return (x * x).sum(-1)


def objective(x, u, prev, rel, gap, velocity, radius, safety):
    """Smooth costs for tracking, framing, near misses and action slew."""
    dist = jnp.sqrt(norm2(rel) + 1e-5)
    body = (ph.rotation(x).mT @ rel[..., None])[..., 0]
    angle = 1.0 - body[:, 0] / dist
    delta = (u - prev) / direct.SCALE
    close = jax.nn.relu(0.49 - dist)
    barrier = jax.nn.relu(0.22 - gap)
    tracking = 4 * (dist - radius) ** 2 + 1.5 * rel[:, 2] ** 2
    framing = 8 * angle + 25 * jax.nn.relu(angle - 0.052)
    smooth = 0.025 * norm2(x[:, 10:13]) + 0.07 * norm2(delta)
    dv = norm2(velocity - x[:, 7:10])
    cost = tracking + framing + smooth + 0.19 * dv + safety * (100 * barrier**2 + 60 * close**2)
    return jnp.stack([jnp.log1p(cost), dist, angle, gap <= 0, close > 0, dv, norm2(delta)], -1)


def safety_objective(x, u, prev, rel, gap, anchor, safety=1.0):
    """Penalty on near contacts, with a trust region around a trained policy."""
    dist = jnp.sqrt(norm2(rel) + 1.0e-6)
    cosine = jnp.sum(ph.rotation(x)[:, :, 0] * rel, -1) / dist
    angle = 1.0 - cosine
    margin = jax.nn.relu(0.32 - gap)
    # Bias towards extra room for near misses. Preserve the task plateaux.
    risk = 12 * margin**2 + 75 * jax.nn.relu(0.11 - gap) ** 2
    framing = 0.25 * angle + 6 * jax.nn.relu(angle - 0.052) + 22 * jax.nn.relu(angle - 0.195)
    tracking = jax.nn.relu(dist - 1.88) ** 2 + 0.02 * (dist - 1.0) ** 2
    smooth = 0.003 * norm2(x[:, 10:13]) + 0.01 * norm2((u - prev) / direct.SCALE)
    drift = norm2((u - anchor) / direct.SCALE)
    cost = safety * risk + tracking + framing + smooth + 0.06 * drift
    return jnp.stack([jnp.log1p(cost), dist, angle, gap <= 0, margin > 0, risk, drift], -1)


def forward(p, scene, state, args, anchor=None):
    ids, t, x, prev, h = state
    obs = scene.obstacles[ids]

    def body(carry, pair):
        x, prev, h = carry
        target, later = pair
        z = direct.observe(x, prev, h, obs, args.mode)
        # Discrete rays change identity at tangencies. Backpropagate through the
        # flight and collision distances, treating the range scan as measured.
        z = jnp.concatenate([z[:, :28], jax.lax.stop_gradient(z[:, 28:])], -1)
        u = direct.action(p, z, args.mode)
        y, gap = flight.advance(x, u, scene.domain[ids], target, later, obs)
        rel = later - y[:, :3]
        if anchor is not None:
            baseline = jax.lax.stop_gradient(direct.action(anchor, z, args.mode))
            stats = safety_objective(y, u, prev, rel, gap, baseline, args.safety)
        else:
            stats = objective(
                y, u, prev, rel, gap, (later - target) / ph.DT, args.radius, args.safety
            )
        nxt = (y, u, direct.shift(h, rel))
        nxt = jax.tree.map(
            lambda v: jax.lax.stop_gradient(v) * (1.0 - args.decay) + args.decay * v, nxt
        )
        return nxt, (stats.mean(0), gap)

    window = scene.target[t + jnp.arange(args.horizon + 1)[:, None], ids]
    final, (stats, gap) = jax.lax.scan(body, (x, prev, h), (window[:-1], window[1:]))
    avg = stats.mean(0)
    done = (
        (t + args.horizon * 2 >= len(scene.target))
        | (gap.min(0) <= 0)
        | (norm2(final[2][:, 0]) > 12.0)
    )
    return avg[0], (avg, (ids, t + args.horizon, *final), done)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=direct.MODES, default="local")
    ap.add_argument("--seed", type=int, default=176)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pool", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=768)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--end-speed", type=float, default=12.0)
    ap.add_argument("--horizon", type=int, default=75)
    ap.add_argument("--interval", type=int, default=200)
    ap.add_argument("--radius", type=float, default=0.8)
    ap.add_argument("--safety", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=0.00035)
    ap.add_argument("--decay", type=float, default=0.985)
    ap.add_argument("--guard", action="store_true", help="Fine-tune near contacts around --init")
    ap.add_argument("--surge", action="store_true", help="adapt to repeated stop-and-go paths")
    args = ap.parse_args()
    if (
        min(args.steps, args.horizon, args.interval, args.pool, args.batch, args.stages) < 1
        or not np.isfinite(args.lr)
        or args.lr <= 0
    ):
        ap.error("use positive dimensions, update counts and learning rate")
    if args.guard and not args.init:
        ap.error("--guard requires --init")
    if args.steps % args.stages or not 0 < args.horizon <= 1500:
        ap.error("use equal stages and a horizon fitting in a 30 s episode")
    key = jax.random.key(args.seed)
    if args.init:
        p, mode, style = direct.load(args.init)
        if style != "track" or mode != args.mode:
            ap.error("mismatched actor")
        args.init_sha256 = hashlib.sha256(args.init.read_bytes()).hexdigest()
    else:
        if args.mode == "raw":
            ap.error("raw needs a trained --init policy")
        p = jax.jit(warm_start)(key)
    fields = ["near", "risk", "drift"] if args.guard else ["close", "velocity_mse", "slew"]
    cfg = direct.setup(
        args, ["loss", "distance", "angular_cost", "contact", *fields, "resets", "grad_norm"]
    )
    anchor = p if args.guard else None
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.08)),
    )
    a = opt.init(p)

    def reset(s, key):
        return amp.reset(s, jax.random.randint(key, (args.batch,), 0, args.pool))

    @jax.jit
    def update(p, a, s, state, key):
        (_, (avg, raw, done)), g = jax.value_and_grad(forward, has_aux=True)(
            p, s, state, args, anchor
        )
        new = reset(s, key)
        carry = tuple(
            jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), y, x) for x, y in zip(raw, new)
        )
        updates, a = opt.update(g, a, p)
        metrics = jnp.concatenate([avg, jnp.array([done.mean(), optax.global_norm(g)])])
        return optax.apply_updates(p, updates), a, carry, metrics

    rows = []
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        if (step - 1) % (args.steps // args.stages) == 0:
            stage = (step - 1) // (args.steps // args.stages)
            speed = args.speed + (args.end_speed - args.speed) * stage / max(args.stages - 1, 1)
            s = jax.tree.map(
                jnp.asarray,
                paper_scenes.surge_batch(args.seed + stage * 1000, args.pool, args.count, speed)
                if args.surge
                else paper_scenes.batch(
                    args.seed + stage * 1000, args.pool, 30, count=args.count, speed=speed
                ),
            )
            state = reset(s, jax.random.fold_in(key, 1000000 + stage))
            print(
                f"Started stage {stage} at {speed} m/s in {time.monotonic() - start:.1f}s",
                flush=True,
            )
        p, a, state, stats = update(p, a, s, state, jax.random.fold_in(key, step))
        rows.append(stats)
        if step % args.interval == 0 or step == args.steps:
            direct.report(cfg, step, time.monotonic() - start, rows)
            direct.save(args.out / "actor.npz", p, args.mode, "track", step)
        if step % (args.steps // args.stages) == 0:
            direct.save(args.out / f"stage{stage}.npz", p, args.mode, "track", step)


if __name__ == "__main__":
    main()
