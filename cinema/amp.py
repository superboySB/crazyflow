"""On-policy JAX PPO/AMP refinement on a frozen Crazyflow reference tracker."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import flight, policy, scenes
from . import physics as ph
from .priors import STYLES, expert_pairs
from .tb import log_record

STD = jnp.array([0.25, 0.22, 0.22, 0.18])
LIMIT = jnp.array([1.4, 0.55, 0.55, 0.45])
AXIS = jnp.arange(30) * jnp.pi / 15
RAYS = jnp.stack([jnp.cos(AXIS), jnp.sin(AXIS)], -1)


def distances(x, obs):
    """First intersection of 30 world-horizontal rays with walls or a cylinder."""
    origin = x[:, None, :2]
    d = jnp.where(jnp.abs(RAYS) > 1e-6, RAYS, 1.0e-6)
    ray = ((10 * jnp.sign(d) - origin) / d).min(-1)
    if obs.shape[1]:
        offset = obs[:, :, :2] - origin
        along = offset @ RAYS.T
        r2 = obs[:, :, 2:3] ** 2
        disc = along**2 - jnp.sum(offset**2, -1, keepdims=True) + r2
        roots = jnp.where((disc >= 0) & (along > 0), along - jnp.sqrt(jnp.maximum(0.0, disc)), 30.0)
        ray = jnp.minimum(ray, roots.min(1))
    return jnp.clip(ray, 0.0, 30.0)


def features(x, h):
    r = ph.rotation(x)
    return jnp.concatenate(
        [
            r[:, :2].reshape(len(x), 6),
            policy.mv(r.mT, x[:, 7:10]),
            x[:, 10:13],
            h.reshape(len(x), 12),
        ],
        -1,
    )


def observation(x, prev, h, obs):
    r = ph.rotation(x)
    return jnp.concatenate(
        [
            r[:, :2].reshape(len(x), 6),
            x[:, 7:10] / 4,
            x[:, 10:13] / 5,
            (prev - ph.HOVER) / policy.SCALE,
            h.reshape(len(x), 12) / 3,
            distances(x, obs) / 10,
        ],
        -1,
    )


def init(key, dims, scale):
    p = {}
    for i, (a, b) in enumerate(zip(dims, dims[1:])):
        w = jax.random.normal(jax.random.fold_in(key, i), (a, b)) / a**0.5
        p[f"w{i}"] = w * (scale if i == 2 else 1.4)
        p[f"b{i}"] = jnp.zeros(b)
    return p


def network(p, x, activation):
    x = activation(x @ p["w0"] + p["b0"])
    x = activation(x @ p["w1"] + p["b1"])
    return x @ p["w2"] + p["b2"]


def actor(p, z):
    out = network(p, z, jnp.tanh)
    return out[..., :4], out[..., 4]


def inference(params, x, prev, h, obs, base):
    mean, _ = actor(params, observation(x, prev, h, obs))
    return jnp.clip(base + LIMIT * jnp.tanh(mean), ph.LOW, ph.HIGH)


def logprob(raw, mu):
    return -0.5 * jnp.sum(((raw - mu) / STD) ** 2, -1)


def reward(x, u, prev, rel, crash, success):
    ray = policy.mv(ph.rotation(x).mT, rel)
    dist = jnp.maximum(jnp.linalg.norm(ray, axis=-1), 1e-6)
    frame = jnp.arccos(jnp.clip(ray[:, 0] / dist, -1, 1))
    inside = (
        (ray[:, 0] > 0)
        & (jnp.abs(ray[:, 1]) <= ray[:, 0] * 1.19175359)
        & (jnp.abs(ray[:, 2]) <= ray[:, 0] * 0.78128563)
    )
    track = 2.0 * jnp.minimum(1.0, (4.0 - abs(dist - 1.0)) / 3)
    aim = 2.5 * jnp.minimum(1.0, (jnp.pi - frame) / jnp.deg2rad(160.0))
    smooth = 0.0002 * (abs(u - prev) + (u - prev) ** 2).sum(-1)
    angular = 0.0001 * (x[:, 10:13] ** 2 * jnp.array([0.0005, 0.0005, 0.0002])).sum(-1)
    # All style training worlds have zero pillars, hence constant obstacle term.
    return (
        track
        + aim
        + 1.5
        - smooth
        - angular
        - 6 * (~inside)
        - (50 * jnp.linalg.norm(x[:, 7:10], axis=-1) + 10) * crash
        + 20 * success
    )


def reset(s, ids):
    x = s.initial[ids]
    h = jnp.tile((s.target[0, ids] - x[:, :3])[:, None, :], (1, 4, 1))
    return ids, jnp.zeros_like(ids), x, jnp.broadcast_to(ph.HOVER, (len(ids), 4)), h


def collect(tracker, p, s, carry, key, horizon):
    def body(state, k):
        ids, t, x, prev, h = state
        ref = s.ref[t, ids]
        target = s.target[t, ids]
        later = s.target[t + 1, ids]
        obs = s.obstacles[ids]
        z = observation(x, prev, h, obs)
        mu, val = actor(p, z)
        ka, kr = jax.random.split(k)
        raw = mu + STD * jax.random.normal(ka, mu.shape)
        cmd = jnp.clip(
            policy.act(tracker, x, prev, ref, h[:, 0], h[:, 1]) + LIMIT * jnp.tanh(raw),
            ph.LOW,
            ph.HIGH,
        )
        y, gap = flight.advance(x, cmd, s.domain[ids], target, later, obs)
        rel = later - y[:, :3]
        hh = jnp.concatenate([rel[:, None], h[:, :3]], 1)
        transitions = jnp.concatenate([features(x, h), features(y, hh)], -1)
        crash = gap <= 0
        timeout = t + 1 >= len(s.ref) - 1
        task = reward(y, cmd, prev, rel, crash, timeout & ~crash)
        done = crash | timeout
        new = reset(s, jax.random.randint(kr, ids.shape, 0, len(s.initial)))
        carry = tuple(
            jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a)
            for a, b in zip((ids, t + 1, y, cmd, hh), new)
        )
        return carry, (z, raw, logprob(raw, mu), val, task, transitions, done, crash)

    carry, rollout = jax.lax.scan(body, carry, jax.random.split(key, horizon))
    ids, _, x, prev, h = carry
    _, last = actor(p, observation(x, prev, h, s.obstacles[ids]))
    return carry, rollout, last


def advantages(r, v, last, done):
    def step(g, z):
        r, v, nxt, term = z
        a = r - v + 0.99 * (~term) * (nxt + 0.95 * g)
        return a, a

    nxt = jnp.concatenate((v[1:], last[None]))
    return jax.lax.scan(step, jnp.zeros_like(last), (r, v, nxt, done), reverse=True)[1]


def ppo_loss(p, z, raw, old, adv, returns):
    mu, v = actor(p, z)
    diff = logprob(raw, mu) - old
    ratio = jnp.exp(jnp.clip(diff, -15.0, 15.0))
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.2) * adv).mean()
    vf = ((returns - v) ** 2).mean()
    return pg + 0.5 * vf, jnp.array([pg, vf, (ratio - 1.0 - diff).mean()])


def disc(d, x):
    return network(d, x, jax.nn.relu)[..., 0]


def discriminator_loss(d, real, fake):
    grad = jax.grad(lambda x: disc(d, x).sum())(real)
    return ((disc(d, real) - 1) ** 2 + (disc(d, fake) + 1) ** 2 + 10 * (grad**2).sum(-1)).mean()


def make_update(opt, opt_d, horizon):
    @jax.jit
    def update(state, tracker, s, expert, center, scale, key):
        p, a, d, b, carry = state
        ks, kp, kd, kf = jax.random.split(key, 4)
        carry, data, last = collect(tracker, p, s, carry, ks, horizon)
        z, raw, old, val, task, trans, done, crash = data
        fake = jnp.clip((trans.reshape(-1, 48) - center) / scale, -8, 8)
        score = disc(d, fake).reshape(task.shape)
        style = jnp.clip(1 - 0.25 * (score - 1.0) ** 2, 0.0, 1.0)
        adv = advantages((0.35 * task + 12 * style) / 100.0, val, last, done)
        batch = (z, raw, old, (adv - adv.mean()) / (adv.std() + 1e-6), adv + val)
        # Five shuffled PPO minibatches per pass, one discriminator update.
        order = jax.random.permutation(kp, task.size).reshape(5, -1)

        def learn(state, idx):
            params, adam = state
            mini = [x.reshape((-1,) + x.shape[2:])[idx] for x in batch]
            (_, stats), g = jax.value_and_grad(ppo_loss, has_aux=True)(params, *mini)
            updates, adam = opt.update(g, adam, params)
            return (optax.apply_updates(params, updates), adam), stats

        (p, a), stats = jax.lax.scan(learn, (p, a), order)
        demo = expert[jax.random.randint(kd, (512,), 0, len(expert))]
        simulated = fake[jax.random.randint(kf, (512,), 0, len(fake))]
        dl, g = jax.value_and_grad(discriminator_loss)(d, demo, simulated)
        updates, b = opt_d.update(g, b, d)
        d = optax.apply_updates(d, updates)
        metrics = jnp.array([task.mean(), style.mean(), crash.mean(), dl, *stats.mean(0)])
        return (p, a, d, b, carry), metrics

    return update


def load(path, style, tracker):
    with np.load(path) as data:
        if (
            str(data["style"]) != style
            or str(data["tracker_sha256"]) != hashlib.sha256(tracker.read_bytes()).hexdigest()
        ):
            raise ValueError("style or tracker mismatch for PPO residual")
        params = {k[2:]: jnp.asarray(data[k]) for k in data if k.startswith("p_")}
        for i, (m, n) in enumerate(((58, 128), (128, 128), (128, 5))):
            for k, shape in ((f"w{i}", (m, n)), (f"b{i}", (n,))):
                if k not in params or params[k].shape != shape or not np.isfinite(params[k]).all():
                    raise ValueError(f"invalid PPO parameter {k}")
        return params


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--style", choices=STYLES, required=True)
    ap.add_argument("--tracker", type=Path, default=Path("assets/models/base61/actor.npz"))
    ap.add_argument("--loops", type=Path, default=Path("assets/models/loops.npz"))
    ap.add_argument("--source", type=Path)
    ap.add_argument(
        "--shot-only",
        action="store_true",
        help="Train on the maneuver instead of the whole follow segment",
    )
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--batch", type=int, default=200)
    ap.add_argument("--horizon", type=int, default=80)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--seed", type=int, default=73)
    ap.add_argument("--lr", type=float, default=0.00015)
    ap.add_argument("--interval", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists() or args.batch * args.horizon % 5:
        ap.error("choose a fresh --out and a rollout divisible into five batches")
    tracker = policy.load(args.tracker)
    digest = hashlib.sha256(args.tracker.read_bytes()).hexdigest()
    cfg = {
        **vars(args),
        "device": str(jax.devices()[0]),
        "tracker_sha256": digest,
        "update_names": ["task", "style", "crash", "disc", "policy", "value", "kl"],
    }
    (out / "config.json").write_text(json.dumps(cfg, default=str, indent=2) + "\n")
    print(cfg, flush=True)
    seconds = (
        {"orbit": 8, "approach": 4, "powerloop": 2, "corkscrew": 2}[args.style]
        if args.shot_only
        else 30
    )
    s = jax.tree.map(
        jnp.asarray,
        scenes.batch(
            args.style, args.seed + 20000, args.pool, seconds, loops=args.loops, training=True
        ),
    )
    pairs = expert_pairs(args.style, args.source)
    center = jnp.asarray(pairs.mean(0))
    scale = jnp.asarray(
        np.maximum(pairs.std(0), np.tile([0.4] * 6 + [1.0] * 6 + [1.0] * 12, 2)), jnp.float32
    )
    expert = jnp.clip((jnp.asarray(pairs) - center) / scale, -8, 8)
    k1, k2, k3, key = jax.random.split(jax.random.key(args.seed), 4)
    p = init(k1, [58, 128, 128, 5], 0.01)
    d = init(k2, [48, 1024, 512, 1], 0.5)
    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(args.lr, args.steps * 5, alpha=0.1)),
    )
    opt_d = optax.adam(0.0001)
    carry = reset(s, jax.random.randint(k3, (args.batch,), 0, args.pool))
    state = (p, opt.init(p), d, opt_d.init(d), carry)
    update = make_update(opt, opt_d, args.horizon)
    start = time.monotonic()
    rows = []
    for step in range(1, args.steps + 1):
        state, metrics = update(
            state, tracker, s, expert, center, scale, jax.random.fold_in(key, step)
        )
        rows.append(metrics)
        if step % args.interval == 0 or step == args.steps:
            avg = np.asarray(rows).mean(0)
            if not np.isfinite(avg).all():
                raise FloatingPointError(f"nonfinite update at step {step}")
            rows = []
            report = dict(
                step=step,
                seconds=round(time.monotonic() - start, 2),
                samples=step * args.batch * args.horizon,
                update=avg.tolist(),
            )
            print(json.dumps(report), flush=True)
            log_record(out, report, cfg)
            with (out / "metrics.jsonl").open("a") as f:
                print(json.dumps(report), file=f)
            np.savez(
                out / "residual.npz",
                style=args.style,
                tracker_sha256=digest,
                **{"p_" + k: np.asarray(v) for k, v in state[0].items()},
                **{"d_" + k: np.asarray(v) for k, v in state[2].items()},
                center=center,
                scale=scale,
            )


if __name__ == "__main__":
    main()
