"""Fine-tune tracking on moving-subject windows, camera composition and clearance."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import flight, policy, scenes
from . import physics as ph
from .tb import log_record


def pool(seed, n, difficult=False):
    # New independent paths for every speed bin. No evaluation data is read.
    sets = [
        scenes.batch(
            "track",
            seed + 31200 + i,
            n,
            12,
            count=20,
            stress=1.6,
            speed=speed,
            path=path,
            training=True,
        )
        for i, (speed, path) in enumerate(
            [
                (3.0, "random"),
                (4.0, "random"),
                (5.0, "random"),
                (5.8, "random"),
                (3.4, "stop"),
                (4.8, "climb"),
            ]
            + ([(6.25, "random"), (4.15, "stop"), (3.85, "stop")] if difficult else [])
        )
    ]
    return scenes.Scene(
        *(jnp.array(np.concatenate(xs, axis=int(i < 2))) for i, xs in enumerate(zip(*sets)))
    )


def objective(p, pool, key, b, horizon, framing):
    ki, kt, kn = jax.random.split(key, 3)
    ids = jax.random.randint(ki, (b,), 0, len(pool.initial))
    t = jax.random.randint(kt, (b,), 0, len(pool.ref) - horizon)
    t = jnp.arange(horizon + 1)[:, None] + t
    refs = pool.ref[t, ids]
    targets = pool.target[t, ids]
    obs = pool.obstacles[ids]
    domain = pool.domain[ids]
    r = refs[0]
    noise = jax.random.normal(kn, (b, 12))
    motors = jnp.broadcast_to(ph.rpm(r[:, 13:14] * ph.MASS / 4), (b, 4))
    x = jnp.concatenate(
        [
            r[:, :3] + noise[:, :3] * 0.08,
            ph.integrate(r[:, 3:7], noise[:, 3:6] * 0.075),
            r[:, 7:10] + noise[:, 6:9] * 0.21,
            r[:, 10:13] + noise[:, 9:] * 0.3,
            motors,
        ],
        -1,
    )

    def tick(state, inputs):
        ref, r1, target, later = inputs
        x, prev, old = state
        rel = target - x[:, :3]
        u = policy.act(p, x, prev, ref, rel, old)
        y, _ = ph.step(x, u, domain)
        ray = policy.mv(ph.rotation(y).mT, later - y[:, :3])
        gap = flight.clearance(y[:, :3], later, obs)

        def norm(a):
            return jnp.sum(a * a, -1)

        position = norm(y[:, :3] - r1[:, :3])
        velocity = norm(y[:, 7:10] - r1[:, 7:10])
        smooth = norm((u - prev) / policy.SCALE)
        danger = jax.nn.relu(0.14 - gap) ** 2
        direction = ray / jnp.sqrt(norm(ray)[:, None] + 1e-6)
        misses = jax.nn.relu(0.87 - direction[:, 0]) ** 2
        framing_loss = 1 - direction[:, 0] + 14 * misses
        cost = (
            12 * position + 0.52 * velocity + framing * framing_loss + 50 * danger + 0.08 * smooth
        )
        scores = jnp.stack([jnp.log1p(cost), position, velocity, framing_loss, danger, smooth], -1)
        return (y, u, rel), scores.mean(0)

    traces = jax.lax.scan(
        tick,
        (x, r[:, 13:], targets[0] - x[:, :3]),
        (refs[:-1], refs[1:], targets[:-1], targets[1:]),
    )[1].mean(0)
    return traces[0], traces


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", type=Path, default=Path("assets/models/hard61/actor.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--difficult", action="store_true")
    ap.add_argument("--lr", type=float, default=0.0007)
    ap.add_argument("--framing", type=float, default=1.5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2100)
    ap.add_argument("--horizon", type=int, default=80)
    ap.add_argument("--per-bin", type=int, default=96)
    ap.add_argument("--interval", type=int, default=100)
    ap.add_argument("--seed", type=int, default=83)
    args = ap.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if (out / "config.json").exists():
        raise FileExistsError("choose a new --out")
    cfg = {
        **vars(args),
        "device": str(jax.devices()[0]),
        "update_names": ["loss", "pos", "vel", "framing", "danger", "smooth", "gradient"],
    }
    (out / "config.json").write_text(json.dumps(cfg, default=str, indent=2) + "\n")
    print(cfg, flush=True)
    p = policy.load(args.init)
    if p["w1"].shape[0] != policy.NOBS:
        ap.error("start with a 32D BPTT policy")
    if args.camera:
        p["w1"] = jnp.pad(p["w1"], ((0, 5), (0, 0)))
    data = pool(args.seed, args.per_bin, args.difficult)
    opt = optax.chain(
        optax.clip_by_global_norm(0.6),
        optax.adam(optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.08)),
    )
    optimizer = opt.init(p)

    @jax.jit
    def update(p, opt_state, data, key):
        (_, metrics), grad = jax.value_and_grad(objective, has_aux=True)(
            p, data, key, args.batch, args.horizon, args.framing
        )
        upd, opt_state = opt.update(grad, opt_state, p)
        return optax.apply_updates(p, upd), opt_state, jnp.append(metrics, optax.global_norm(grad))

    start = time.monotonic()
    rows = []
    for i in range(1, args.steps + 1):
        p, optimizer, metrics = update(
            p, optimizer, data, jax.random.fold_in(jax.random.key(args.seed), i)
        )
        rows.append(metrics)
        if i % args.interval == 0 or i == args.steps:
            values = np.asarray(rows).mean(0)
            if not np.isfinite(values).all():
                raise FloatingPointError("nonfinite training")
            rows = []
            report = dict(
                step=i,
                samples=i * args.batch * args.horizon,
                seconds=round(time.monotonic() - start, 2),
                update=values.tolist(),
            )
            print(json.dumps(report), flush=True)
            log_record(out, report, cfg)
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(report), file=f)
            policy.save(out / "actor.npz", p, step=i, seed=args.seed)


if __name__ == "__main__":
    main()
