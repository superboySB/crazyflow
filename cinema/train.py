"""BPTT on perturbed shots, with optional action-conditioned latent prediction."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax.scipy.spatial.transform import Rotation

from . import physics as ph
from . import policy as net
from .tb import log_record


def samples(key, bank, b, horizon, scale):
    """Mix local accelerating shots and randomized windows through pitch/roll loops."""
    noise = jax.random.normal(key, (b, 32))
    a = noise[:, 0]
    index = (jax.nn.sigmoid(a * 1.6) * 4).astype(int)
    # Hold out the middle size of each family (indices 2, 8), and largest size (5, 11).
    index = index + (index >= 2) + 6 * (noise[:, 1] > 0)
    i0 = (jax.nn.sigmoid(1.65 * noise[:, 2]) * (101 - horizon)).astype(int)
    ref = bank[jnp.arange(horizon + 1)[:, None] + i0, index, :17]
    t = jnp.arange(horizon + 1)[:, None, None] * ph.DT
    v = noise[:, 3:6] * jnp.array([1.5, 1.5, 0.35])
    acc = noise[:, 6:9] * jnp.array([1.4, 1.4, 0.65])
    z = noise[:, 9:10] * 1.25
    vel = v + acc * t
    force = acc + 0.51 * vel + jnp.array([0.0, 0.0, 9.81])
    thrust = jnp.linalg.norm(force, axis=-1, keepdims=True)
    up = force / thrust
    yaw = t * z
    left = jnp.concatenate([-jnp.sin(yaw), jnp.cos(yaw), yaw * 0], -1)
    fwd = jnp.cross(left, up)
    fwd = fwd / jnp.linalg.norm(fwd, axis=-1, keepdims=True)
    rot = jnp.stack([fwd, jnp.cross(up, fwd), up], -1)
    quat = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat().reshape(horizon + 1, b, 4)
    w = rot[..., 2, :] * z
    gentle = jnp.concatenate([v * t + 0.5 * acc * t**2, quat, vel, w, thrust, w], -1)
    ref = jnp.where((noise[:, 10] > 0.0)[None, :, None], gentle, ref)
    x = ref[0]
    active = (noise[:, 10] <= 0.0)[:, None]
    # Initialize RPM from the solved trajectory, used only as a simulator reset.
    rpm = jnp.where(active, bank[i0, index, 17:], ph.rpm(x[:, 13:14] * ph.MASS / 4))
    q = ph.integrate(x[:, 3:7], noise[:, 11:14] * scale * 0.065)
    x = jnp.concatenate(
        [
            x[:, :3] + scale * 0.155 * noise[:, 14:17],
            q,
            x[:, 7:10] + scale * 0.23 * noise[:, 17:20],
            x[:, 10:13] + scale * 0.24 * noise[:, 20:23],
            rpm * (1 + 0.01 * scale * noise[:, 23:24]),
        ],
        -1,
    )
    domain = jnp.array([1.0, 0.0, 0.0, 0.0]) + scale * jnp.clip(noise[:, 24:28], -2, 2) * jnp.array(
        [0.026, 0.19, 0.19, 0.12]
    )
    return ref, x, domain


def loss(p, ema, key, bank, b, horizon, scale, aux):
    refs, x, domain = samples(key, bank, b, horizon, scale)

    def forward(carry, pair):
        x, prev = carry
        r, r1 = pair
        obs = net.observe(x, prev, r)
        u, h = net.command(p, obs, r[:, 13:])
        y, _ = ph.step(x, u, domain)

        def sq(y):
            return jnp.sum(y * y, -1)

        pos = sq(y[:, :3] - r1[:, :3])
        vel = sq(y[:, 7:10] - r1[:, 7:10])
        att = 1 - jnp.sum(y[:, 3:7] * r1[:, 3:7], -1) ** 2
        rate = sq(y[:, 10:13] - r1[:, 10:13])
        jerk = sq((u - prev) / net.SCALE)
        cost = (
            14 * pos
            + 1.4 * vel
            + 4 * att
            + 0.014 * rate
            + 0.09 * jerk
            + 0.012 * sq((u - r[:, 13:]) / net.SCALE)
        )
        pred = jnp.zeros_like(cost)
        if aux:
            future = net.observe(y, u, r1).at[:, 22:26].set(0)
            target = jax.lax.stop_gradient(net.encode(ema, future))
            z = jnp.concatenate([h, (u - ph.HOVER) / net.SCALE], -1)
            pred = jnp.mean((jnp.tanh(z @ p["predictor"]) - target) ** 2, -1)
        stats = jnp.stack([jnp.log1p(cost) + aux * pred, pos, vel, att, jerk, pred], -1)
        return (y, u), stats.mean(0)

    _, metrics = jax.lax.scan(forward, (x, refs[0, :, 13:]), (refs[:-1], refs[1:]))
    avg = metrics.mean(0)
    return avg[0], avg


def load_bank(path):
    with np.load(path) as d:
        x, u = d["x"], d["u"]
    return jnp.asarray(
        np.concatenate([x[:, :, :13], np.concatenate([u, u[-1:]]), x[:, :, 13:]], -1)
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loops", type=Path, default=Path("assets/models/loops.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--horizon", type=int, default=72, choices=range(8, 101), metavar="8..100")
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--aux", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--interval", type=int, default=100)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        raise FileExistsError(f"select a new --out directory: {out}")
    cfg = {
        **vars(args),
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "update_names": [
            "loss",
            "position_mse",
            "velocity_mse",
            "attitude",
            "jerk",
            "prediction",
            "grad_norm",
        ],
    }
    (out / "config.json").write_text(json.dumps(cfg, default=str, indent=2) + "\n")
    print(cfg, flush=True)
    bank = load_bank(args.loops)
    p = net.init(jax.random.key(args.seed), args.width)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(optax.cosine_decay_schedule(args.lr, args.steps, alpha=0.06)),
    )
    opt_state = opt.init(p)
    evaluate = jax.jit(
        lambda p: loss(p, p, jax.random.key(89998), bank, args.batch, args.horizon, 1.0, 0.0)[1]
    )

    @jax.jit
    def train(p, ema, opt_state, key, scale):
        (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(
            p, ema, key, bank, args.batch, args.horizon, scale, args.aux
        )
        updates, opt_state = opt.update(grads, opt_state, p)
        p = optax.apply_updates(p, updates)
        return (
            p,
            optax.incremental_update(p, ema, 0.02),
            opt_state,
            jnp.append(metrics, optax.global_norm(grads)),
        )

    start = time.monotonic()
    ema = p
    updates = []
    for i in range(args.steps + 1):
        if i:
            scale = args.scale * min(1.0, 0.5 + 2 * i / args.steps)
            p, ema, opt_state, metrics = train(
                p, ema, opt_state, jax.random.fold_in(jax.random.key(args.seed + 500), i), scale
            )
            updates.append(metrics)
        if i % args.interval == 0 or i == args.steps:
            scores = np.asarray(evaluate(p))
            mean = np.asarray(updates).mean(0).tolist() if updates else []
            if not np.isfinite(mean + scores.tolist()).all():
                raise FloatingPointError(f"diverged by step {i}")
            report = dict(
                step=i,
                samples=i * args.batch * args.horizon,
                seconds=round(time.monotonic() - start, 2),
                loss=float(scores[0]),
                position_rmse=float(np.sqrt(scores[1])),
                velocity_rmse=float(np.sqrt(scores[2])),
                update=mean,
            )
            print(json.dumps(report), flush=True)
            log_record(out, report, cfg)
            with (out / "metrics.jsonl").open("a") as stream:
                print(json.dumps(report), file=stream)
            net.save(out / "actor.npz", p, seed=args.seed, step=i)
            updates = []


if __name__ == "__main__":
    main()
