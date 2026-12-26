"""Direct CTBR PPO with S1–S13. Optional paired-transition AMP for individual styles."""

import argparse
import hashlib
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import amp, direct, flight, paper_scenes, paper_task, priors, scenes
from . import physics as ph


def collect(p, scene, carry, key, horizon, mode, std, continuous):
    def step(carry, key):
        ids, t, x, prev, h = carry
        sample, reset = jax.random.split(key)
        obs = scene.obstacles[ids]
        z = direct.encode(direct.observe(x, prev, h, obs, mode), mode)
        mean, v = amp.actor(p, z)
        a = mean + std * jax.random.normal(sample, mean.shape)
        u = jnp.clip(ph.HOVER + direct.SCALE * a, ph.LOW, ph.HIGH)
        later = scene.target[t + 1, ids]
        y, gap = flight.advance(x, u, scene.domain[ids], scene.target[t, ids], later, obs)
        rel = later - y[:, :3]
        hh = direct.shift(h, rel)
        crash = gap <= 0
        timeout = t + 1 >= len(scene.target) - 1
        done = crash | timeout
        r = paper_task.reward(y, u, prev, rel, obs, crash, timeout, continuous=continuous)
        pairs = jnp.concatenate([paper_task.features(x, h), paper_task.features(y, hh)], -1)
        fresh = amp.reset(scene, jax.random.randint(reset, ids.shape, 0, len(scene.initial)))
        nxt = tuple(
            jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)
            for a, b in zip((ids, t + 1, y, u, hh), fresh)
        )
        return nxt, (z, a, mean, v, r, pairs, done, crash)

    carry, data = jax.lax.scan(step, carry, jax.random.split(key, horizon))
    ids, _, x, prev, h = carry
    _, last = amp.actor(
        p, direct.encode(direct.observe(x, prev, h, scene.obstacles[ids], mode), mode)
    )
    return carry, data, last


def loss(p, z, a, old, adv, target, std, anchor=None, weight=0.0):
    mu, v = amp.actor(p, z)
    logdiff = 0.5 * jnp.sum(((a - old) / std) ** 2 - ((a - mu) / std) ** 2, -1)
    ratio = jnp.exp(jnp.clip(logdiff, -15, 15))
    pg = -jnp.minimum(adv * ratio, adv * jnp.clip(ratio, 0.8, 1.2)).mean()
    vf = ((v - target) ** 2).mean()
    if anchor is not None:
        # Fixed-covariance Gaussian KL to the frozen starting actor.
        original, _ = amp.actor(anchor, z)
        drift = 0.5 * jnp.sum(((mu - original) / std) ** 2, axis=-1).mean()
        return pg + 0.5 * vf + weight * drift, jnp.array(
            [pg, vf, (ratio - 1 - logdiff).mean(), drift]
        )
    return pg + 0.5 * vf, jnp.array([pg, vf, (ratio - 1 - logdiff).mean()])


def update_fn(opt, opt_d, args, anchor=None):
    @jax.jit
    def update(state, s, expert, center, scale, key):
        p, a, d, b, carry = state
        ks, kp, kd, kf = jax.random.split(key, 4)
        std = jnp.array([1.0, 0.78, 0.78, 0.72]) * args.std
        carry, data, last = collect(p, s, carry, ks, args.horizon, args.mode, std, args.continuous)
        z, raw, mu, val, task, trans, done, crash = data
        r = task
        style = jnp.zeros_like(task)
        dl = jnp.array(0.0)
        if args.style != "track":
            fake = jnp.clip((trans.reshape(-1, 48) - center) / scale, -8, 8)
            score = amp.disc(d, fake).reshape(task.shape)
            style = jnp.clip(1 - 0.25 * (score - 1) ** 2, 0.0, 1.0)
            r = 0.35 * task + 12 * style
            demo = expert[jax.random.randint(kd, (512,), 0, len(expert))]
            simulated = fake[jax.random.randint(kf, (512,), 0, len(fake))]
            dl, g = jax.value_and_grad(amp.discriminator_loss)(d, demo, simulated)
            updates, b = opt_d.update(g, b, d)
            d = optax.apply_updates(d, updates)
        adv = amp.advantages(r / 100.0, val, last, done)
        batch = (z, raw, mu, (adv - adv.mean()) / (adv.std() + 1e-6), adv + val)
        order = jax.random.permutation(kp, task.size).reshape(5, -1)

        def learn(state, idx):
            params, adam = state
            mini = [x.reshape((-1,) + x.shape[2:])[idx] for x in batch]
            (_, stats), g = jax.value_and_grad(loss, has_aux=True)(
                params, *mini, std, anchor, args.anchor
            )
            updates, adam = opt.update(g, adam, params)
            return (optax.apply_updates(params, updates), adam), stats

        (p, a), stats = jax.lax.scan(learn, (p, a), order)
        return (p, a, d, b, carry), jnp.array(
            [task.mean(), style.mean(), crash.mean(), dl, *stats.mean(0), (done & ~crash).mean()]
        )

    return update


def dataset(args, stage):
    seed = args.seed + stage * 1000
    if args.style == "track":
        speed = args.speed + (args.end_speed - args.speed) * stage / max(args.stages - 1, 1)
        if args.surge:
            return paper_scenes.surge_batch(seed, args.pool, args.count, speed)
        return paper_scenes.batch(seed, args.pool, 30, count=args.count, speed=speed)
    seconds = dict(orbit=8, approach=4, corkscrew=2, powerloop=2)[args.style]
    return scenes.batch(args.style, seed, args.pool, seconds, training=True)._replace(ref=None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=direct.MODES, default="raw")
    ap.add_argument("--style", choices=scenes.STYLES, default="track")
    ap.add_argument("--init", type=Path)
    ap.add_argument("--seed", type=int, default=172)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--count", type=int, default=15)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--std", type=float, default=0.23)
    ap.add_argument("--speed", type=float, default=4.0)
    ap.add_argument("--end-speed", type=float, default=12.0)
    ap.add_argument("--stages", type=int, default=5)
    ap.add_argument("--interval", type=int, default=500)
    ap.add_argument("--continuous", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--anchor", type=float, default=0.0, help="KL coefficient to keep the initial direct policy"
    )
    ap.add_argument("--surge", action="store_true", help="adapt to repeated stop-and-go paths")
    args = ap.parse_args()
    if args.anchor < 0 or (args.anchor and not args.init):
        ap.error("--anchor must be nonnegative and needs --init")
    if (
        min(args.steps, args.horizon, args.interval, args.pool, args.batch, args.stages) < 1
        or not np.isfinite(args.lr)
        or args.lr <= 0
    ):
        ap.error("use positive dimensions, update counts and learning rate")
    if args.steps % args.stages or args.batch * args.horizon % 5 or args.std <= 0:
        ap.error("use equal stages, five equal minibatches and positive std")
    k1, k2, k3, key = jax.random.split(jax.random.key(args.seed), 4)
    p = amp.init(k1, direct.DIMS, 0.01)
    if args.init:
        p, mode, style = direct.load(args.init)
        if (mode != args.mode and (mode, args.mode) != ("range", "decode")) or style != args.style:
            ap.error("checkpoint encoder or style mismatch")
        args.init_sha256 = hashlib.sha256(args.init.read_bytes()).hexdigest()
    cfg = direct.setup(
        args,
        ["task", "style", "crash", "disc", "policy", "value", "kl"]
        + (["anchor_kl"] if args.anchor else [])
        + ["timeout"],
    )
    d = {}
    expert = center = scale = None
    if args.style != "track":
        d = amp.init(k2, [48, 1024, 512, 1], 0.5)
        pairs = priors.expert_pairs(args.style)
        center = jnp.asarray(pairs.mean(0))
        scale = jnp.asarray(
            np.maximum(pairs.std(0), np.tile([0.4] * 6 + [1.0] * 18, 2)), jnp.float32
        )
        expert = jnp.clip((jnp.asarray(pairs) - center) / scale, -8, 8)
    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(args.lr, args.steps * 5, alpha=0.1)),
    )
    opt_d = optax.adam(0.0001)
    a, b = opt.init(p), opt_d.init(d)
    update = update_fn(opt, opt_d, args, p if args.anchor else None)
    start = time.monotonic()
    rows = []
    for step in range(1, args.steps + 1):
        if (step - 1) % (args.steps // args.stages) == 0:
            stage = (step - 1) // (args.steps // args.stages)
            s = jax.tree.map(jnp.asarray, dataset(args, stage))
            carry = amp.reset(
                s, jax.random.randint(jax.random.fold_in(k3, stage), (args.batch,), 0, args.pool)
            )
            print(f"Started stage {stage} in {time.monotonic() - start:.1f}s", flush=True)
        (p, a, d, b, carry), stats = update(
            (p, a, d, b, carry), s, expert, center, scale, jax.random.fold_in(key, step)
        )
        rows.append(stats)
        if step % args.interval == 0 or step == args.steps:
            direct.report(cfg, step, time.monotonic() - start, rows)
            direct.save(args.out / "actor.npz", p, args.mode, args.style, step)
            if d:
                np.savez(args.out / "critic.npz", **d, center=center, scale=scale)
        if step % (args.steps // args.stages) == 0:
            direct.save(args.out / f"stage{stage}.npz", p, args.mode, args.style, step)


if __name__ == "__main__":
    main()
