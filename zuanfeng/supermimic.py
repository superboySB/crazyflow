"""Online SuperMimic and SuperTrack for RGB flight with body rates and thrust.

SuperMimic learns state increments and a terminal value estimate. SuperTrack
integrates predicted accelerations and directly optimizes tracking costs over
the imagined horizon. Both collect data from Crazyflow and export only the actor.
"""

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import physics as ph
from . import policy as net
from . import task, train, vision
from .tb import log_record

GAMMA = 0.99
LAMBDA = 0.95
FIT = 4


class Samples(NamedTuple):
    """Time-major trajectories collected with the full motor and flight dynamics."""

    state: jax.Array
    following: jax.Array
    prev: jax.Array
    action: jax.Array
    history: jax.Array
    reward: jax.Array


def _init(key: jax.Array, inputs: int, outputs: int) -> net.Params:
    dims = (inputs, 128, 128, outputs)
    p = {}
    for i, k in enumerate(jax.random.split(key, 3)):
        w = jax.random.normal(k, (dims[i], dims[i + 1]))
        p[f"w{i}"] = w * ((1.4 if i < 2 else 0.12) / np.sqrt(dims[i]))
        p[f"b{i}"] = jnp.zeros(dims[i + 1])
    return p


def _mlp(p: net.Params, x: jax.Array) -> jax.Array:
    for i in range(2):
        x = jax.nn.silu(x @ p[f"w{i}"] + p[f"b{i}"])
    return x @ p["w2"] + p["b2"]


def model_step(
    model: net.Params, x: jax.Array, prev: jax.Array, u: jax.Array, d: jax.Array
) -> jax.Array:
    """Decode either model's prediction for one 25 Hz control interval."""
    r = ph.rotation(x)
    v, w, rpm = x[..., 7:10], x[..., 10:13], x[..., 13:]
    obs = jnp.concatenate(
        [
            r[..., 2, :],
            (r.mT @ v[..., None])[..., 0],
            0.4 * w,
            (rpm - 16000) * 0.0005,
            (prev - ph.NEUTRAL) / net.RATE_SCALE,
            (u - ph.NEUTRAL) / net.RATE_SCALE,
            (d[..., :2] - 1) * 6,
            (r.mT @ d[..., 2:, None])[..., 0] * 2,
        ],
        -1,
    )
    y = _mlp(model, obs)
    dv = (r @ y[..., :3, None])[..., 0] * 0.12
    dw = y[..., 3:6] * 1.2
    # For SuperTrack the first six channels represent interval-average body
    # accelerations normalized by 3 m/s² and 30 rad/s² (dt = 0.04 s).
    # Integrating them across six semi-implicit physics ticks gives the factor c.
    c = (ph.TICKS + 1) / (2 * ph.TICKS)
    dp = ph.DT * (v + c * dv)
    dr = ph.DT * (w + c * dw)
    if y.shape[-1] == 16:
        # SuperMimic additionally learns position and rotation residuals.
        dp += (r @ y[..., 10:13, None])[..., 0] * 0.001
        dr += y[..., 13:16] * 0.012
    return jnp.concatenate(
        [x[..., :3] + dp, ph.integrate(x[..., 3:7], dr), v + dv, w + dw, rpm + 1000 * y[..., 6:10]],
        -1,
    )


def fit_loss(model: net.Params, data: tuple) -> jax.Array:
    """Roll out a contiguous physical window without restarting at each label."""
    x0, prev, actions, domains, labels = data
    scale = jnp.array([0.004] * 3 + [0.018] * 4 + [0.1] * 3 + [1.0] * 3 + [1000.0] * 4)

    def body(x: jax.Array, item: tuple) -> tuple:
        last, u, d, target = item
        y = model_step(model, x, last, u, d)
        return y, jnp.mean(((y - target) / scale) ** 2)

    return jax.lax.scan(body, x0, (prev, actions, domains, labels))[1].mean()


def _observe(x: jax.Array, scene: task.Scene, key: jax.Array) -> jax.Array:
    camera = jnp.where(x[:, :1] < -0.27, x, jax.lax.stop_gradient(x))
    rgb = vision.render(
        camera[:, :3], ph.rotation(camera), scene.roll, scene.half, key, augment=True
    )
    return vision.features(rgb)


def _features(x: jax.Array, prev: jax.Array, s: task.Scene, t: jax.Array) -> jax.Array:
    # Privileged features only enter the critic. t can have a separate start per environment.
    ref = s.ref[t, jnp.arange(len(s.initial))]
    return jnp.concatenate(
        [
            6 * (x[..., :3] - ref[..., :3]),
            2 * (x[..., 7:10] - ref[..., 3:6]),
            ph.angles(x) * 2,
            x[..., 10:13] * 0.3,
            (x[..., 13:] - 16000) * 0.0005,
            (prev - ph.NEUTRAL) / net.RATE_SCALE,
            ref[..., :6],
            jnp.broadcast_to(s.roll, x.shape[:-1])[..., None],
            jnp.broadcast_to((t - 18) * 0.1, x.shape[:-1])[..., None],
        ],
        -1,
    )


def _reward(
    y: jax.Array, ticks: jax.Array, prev: jax.Array, u: jax.Array, s: task.Scene, t: jax.Array
) -> jax.Array:
    cost = task.cost(
        y, s.ref[t + 1, jnp.arange(len(y))], s.roll, u / net.RATE_SCALE, prev / net.RATE_SCALE, t
    )
    overlap, margin = task.geometry(ticks, s.roll, s.half)
    worst = jnp.where(overlap, margin, 1.0).min(0)
    gap = task.frame(s.roll)
    local = (gap @ y[..., :3, None])[..., 0]
    speed = (gap @ y[..., 7:10, None])[..., 2, 0]
    tilt = (gap @ ph.rotation(y))[..., 2, :2]
    near = jax.lax.stop_gradient(jnp.exp(-0.5 * (local[:, 0] / 0.085) ** 2))
    align = (
        1800 * local[:, 2] ** 2 + 12 * local[:, 1] ** 2 + 12 * jnp.sum(tilt**2, -1) + 2 * speed**2
    )
    impact = 0.3 * (jax.nn.relu(0.002 - worst) / 0.008) ** 2
    return -jnp.log1p(cost + near * align + impact)


def collect(p: net.Params, s: task.Scene, key: jax.Array, sigma: jax.Array) -> Samples:
    """Collect real noisy policy data with the same action delay used at evaluation."""
    batch = len(s.initial)
    initial = s.initial, jnp.broadcast_to(ph.NEUTRAL, (batch, 4)), net.empty_history(p, batch)
    noise = jax.random.normal(key, (task.N, batch, 4)) * sigma

    def step(carry: tuple, t: jax.Array) -> tuple:
        x, prev, h = carry
        obs = net._inputs(_observe(x, s, s.sensor_keys[t]), ph.angles(x), prev, rate=True)
        mu, memory = net._forward(p, obs, h)
        u = net.OFFSET + net.RATE_SCALE * jnp.clip(mu + noise[t], -1.0, 1.0)
        y, ticks = ph.step(x, prev, u, s.disturbances[t], rate=True)
        reward = _reward(y, ticks, prev, u, s, t)
        return (y, u, memory), Samples(x, y, prev, u, h, reward)

    path = jax.lax.scan(step, initial, jnp.arange(task.N))[1]
    return jax.tree.map(jax.lax.stop_gradient, path)


def lambda_returns(rewards: jax.Array, values: jax.Array) -> jax.Array:
    """Combine rewards and bootstraps, with values[-1] set to zero at true termination."""

    def backward(future: jax.Array, inputs: tuple) -> tuple:
        reward, value = inputs
        target = reward + GAMMA * ((1.0 - LAMBDA) * value + LAMBDA * future)
        return target, target

    return jax.lax.scan(backward, values[-1], (rewards, values[1:]), reverse=True)[1]


def imagine(
    policy: net.Params,
    model: net.Params,
    critic: net.Params | None,
    s: task.Scene,
    path: Samples,
    start: jax.Array,
    keys: jax.Array,
) -> tuple[jax.Array, tuple]:
    """Differentiate through the frozen model, using a critic only for SuperMimic."""
    env = jnp.arange(len(s.initial))
    domain = s.disturbances.mean(1)
    horizon = len(keys)
    initial = path.state[start, env], path.prev[start, env], path.history[start, env]

    @jax.checkpoint
    def decision(carry: tuple, inputs: tuple) -> tuple:
        x, prev, h = carry
        t, k = inputs
        u, memory = net.visual_step(policy, _observe(x, s, k), ph.angles(x), prev, h)
        y = model_step(model, x, prev, u, domain[t, env])
        if critic is None:
            # Keep the same normalized rate penalty as the collection reward.
            cost = task.cost(
                y, s.ref[t + 1, env], s.roll, u / net.RATE_SCALE, prev / net.RATE_SCALE, t
            )
            return (y, u, memory), (-cost, None)
        # Interpolation is only for the imagined overlap cost. Collection and
        # evaluation use the actual six motor and rigid-body integration ticks.
        fraction = (jnp.arange(ph.TICKS) + 1)[:, None, None] / ph.TICKS
        ticks = x + fraction * (y - x)
        reward = _reward(y, ticks, prev, u, s, t)
        return (y, u, memory), (reward, _features(x, prev, s, t))

    times = start + jnp.arange(horizon)[:, None]
    (x, prev, _), (reward, features) = jax.lax.scan(decision, initial, (times, keys))
    if critic is None:
        return -reward.mean(), (reward, None, None)
    end = start + horizon
    terminal = _mlp(critic, _features(x, prev, s, end))[..., 0]
    terminal = jnp.where(end == task.N, 0.0, terminal)
    returns = (reward * GAMMA ** jnp.arange(horizon)[:, None]).sum(0) + GAMMA**horizon * terminal
    return -returns.mean() / horizon, (reward, features, terminal)


def make_step(args: argparse.Namespace, actor: net.Params) -> tuple[tuple, Callable, list[str]]:
    """Build the selected update and metrics for the common TensorBoard logger."""
    if net.control_name(actor) != "rate":
        raise ValueError("Expected an RGB rate policy")
    mimic = getattr(args, "method", "supermimic") == "supermimic"
    batch = args.batch
    env = jnp.arange(batch)
    warmup = min(args.warmup, args.steps // 4)
    model = _init(jax.random.key(args.seed + 2), 26, 16 if mimic else 10)
    critic = _init(jax.random.key(args.seed + 1), 27, 1) if mimic else None
    tx = train.optimizer(args.lr, args.steps - warmup)
    wtx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.001))
    vtx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.0005))

    def advance(carry: tuple, s: task.Scene, key: jax.Array) -> tuple:
        p, opt, m, mopt, v, vopt, it = carry
        sample, windows, offset, pixels = jax.random.split(key, 4)
        sigma = jnp.where(it < warmup, 3 * args.noise, args.noise) * jnp.array(
            [1.0, 1.0, 0.25, 0.7]
        )
        path = collect(p, s, sample, sigma)
        domains = s.disturbances.mean(1)

        def fit(c: tuple, k: jax.Array) -> tuple:
            model, state = c
            start = jax.random.randint(k, (batch,), 0, task.N - FIT + 1)
            idx = start + jnp.arange(FIT)[:, None]
            data = (
                path.state[start, env],
                path.prev[idx, env],
                path.action[idx, env],
                domains[idx, env],
                path.following[idx, env],
            )
            error, grad = jax.value_and_grad(fit_loss)(model, data)
            return train.update(wtx, model, state, grad), error

        (m, mopt), errors = jax.lax.scan(
            fit, (m, mopt), jax.random.split(windows, args.model_updates)
        )
        start = jax.random.randint(offset, (batch,), 0, task.N - args.horizon + 1)
        (al, aux), g = jax.value_and_grad(imagine, has_aux=True)(
            p, m, v, s, path, start, jax.random.split(pixels, args.horizon)
        )
        p, opt = jax.lax.cond(
            it >= warmup, lambda _: train.update(tx, p, opt, g), lambda _: (p, opt), None
        )
        if not mimic:
            metrics = jnp.array(
                [
                    al,
                    errors.mean(),
                    path.reward.mean(),
                    optax.tree.norm(g),
                    (it >= warmup).astype(jnp.float32),
                ]
            )
            return (p, opt, m, mopt, None, None, it + 1), metrics

        reward, features, terminal = jax.tree.map(jax.lax.stop_gradient, aux)
        real = _features(path.state, path.prev, s, jnp.arange(task.N)[:, None])

        def targets(obs: jax.Array, r: jax.Array, last: jax.Array) -> jax.Array:
            values = jnp.concatenate((_mlp(v, obs)[..., 0], last[None]))
            return jax.lax.stop_gradient(lambda_returns(r, values))

        physical = targets(real, path.reward, jnp.zeros_like(terminal))
        predicted = targets(features, reward, terminal)

        def critic_loss(theta: net.Params) -> jax.Array:
            # Real returns anchor the critic during system identification.
            actual = optax.huber_loss(_mlp(theta, real)[..., 0], physical).mean()
            imagined = optax.huber_loss(_mlp(theta, features)[..., 0], predicted).mean()
            return actual + jnp.where(it < warmup, 0.0, imagined)

        vl, vg = jax.value_and_grad(critic_loss)(v)
        v, vopt = train.update(vtx, v, vopt, vg)
        return (p, opt, m, mopt, v, vopt, it + 1), jnp.array(
            [
                al,
                errors.mean(),
                vl,
                reward.mean(),
                path.reward.mean(),
                optax.tree.norm(g),
                terminal.mean(),
                (it >= warmup).astype(jnp.float32),
            ]
        )

    vopt = vtx.init(critic) if mimic else None
    carry = (actor, tx.init(actor), model, wtx.init(model), critic, vopt, jnp.array(0))
    if not mimic:
        return (
            carry,
            advance,
            ["actor_loss", "model_loss", "reward", "gradient_norm", "actor_active"],
        )
    names = [
        "actor_loss",
        "model_loss",
        "critic_loss",
        "imagined_reward",
        "reward",
        "gradient_norm",
        "terminal_value",
        "actor_active",
    ]
    return carry, advance, names


def run(args: argparse.Namespace) -> None:
    """Validate only on Crazyflow and export only RGB policy parameters."""
    random_init = args.init is None or args.init == "random-rate"
    actor = net.init_rate(jax.random.key(args.seed)) if random_init else net.load_policy(args.init)
    carry, advance, names = make_step(args, actor)
    key = jax.random.key(args.seed + 3)

    def step(c: tuple, i: jax.Array) -> tuple:
        k, h, d, n = jax.random.split(jax.random.fold_in(key, i), 4)
        height = jax.random.uniform(h, (args.batch,), minval=args.height_min, maxval=args.height)
        domain = jax.random.uniform(d, (args.batch, 1), minval=args.domain_min, maxval=args.domain)
        s = task.sample(
            k,
            args.batch,
            domain=domain,
            height=height,
            min_roll=args.min_roll,
            max_roll=args.max_roll,
            heading_jitter=np.deg2rad(args.heading_jitter),
        )
        return advance(c, s, n)

    @jax.jit
    def chunk(c: tuple, indices: jax.Array) -> tuple:
        return jax.lax.scan(step, c, indices)

    validate = jax.jit(
        lambda p: train.validation(
            p, args.val_batch, min_roll=args.min_roll, max_roll=args.max_roll
        )
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "device": jax.devices()[0].device_kind,
        "obs": "rgb",
        "control": "rate",
        "method": args.method,
        "init_hash": None
        if random_init
        else hashlib.sha256(Path(args.init).read_bytes()).hexdigest(),
        "validation_seed": train.VALID_SEED,
        "jax": jax.__version__,
        "update_names": names,
        "warmup_steps": min(args.warmup, args.steps // 4),
        "fit_horizon": FIT,
        "gamma": GAMMA if args.method == "supermimic" else None,
        "lambda": LAMBDA if args.method == "supermimic" else None,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config), flush=True)
    start = time.monotonic()
    best = -np.inf
    previous = 0
    elapsed = compilation = 0.0
    for i in [0, *range(args.interval, args.steps, args.interval), args.steps]:
        values = []
        if i:
            indices = jnp.arange(previous + 1, i + 1, dtype=jnp.int32)
            t = time.monotonic()
            compiled = chunk.lower(carry, indices).compile()
            compilation += time.monotonic() - t
            t = time.monotonic()
            carry, updates = jax.block_until_ready(compiled(carry, indices))
            elapsed += time.monotonic() - t
            values = np.asarray(updates).mean(0).tolist()
            previous = i
        stats = np.asarray(validate(carry[0]))
        score = float(stats[:4] @ np.array([0.8, 0.13, 0.02, 0.05]))
        row = dict(zip(train.FIELDS, map(float, stats), strict=True))
        row.update(
            score=score,
            step=i,
            seconds=round(time.monotonic() - start, 3),
            train_seconds=elapsed,
            compile_seconds=compilation,
            decisions_per_second=i * args.batch * task.N / max(1.0e-9, elapsed),
            peak_mib=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**20,
            samples=i * args.batch * task.N,
            update=values,
        )
        if not np.isfinite(stats).all() or not np.isfinite(values).all():
            raise ArithmeticError(f"Nonfinite {args.method} metrics")
        with (out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        log_record(out, row, config)
        print(json.dumps(row), flush=True)
        if score > best:
            best = score
            (out / "best.json").write_text(json.dumps(row, indent=2) + "\n")
            net.save(out / "best.npz", carry[0])
        net.save(out / "last.npz", carry[0])


def main() -> None:
    """Train from an RGB rate checkpoint or a randomly initialized actor."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("supermimic", "supertrack"), default="supermimic")
    parser.add_argument("--init", default="random-rate", help="Rate actor NPZ or random-rate")
    parser.add_argument("--output", required=True)
    for name, default in dict(
        batch=512,
        steps=800,
        interval=100,
        val_batch=512,
        seed=74,
        horizon=10,
        model_updates=8,
        warmup=64,
    ).items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    for name, default in dict(
        lr=0.000012,
        height=0.055,
        height_min=0.052,
        domain=1.0,
        domain_min=0.9,
        min_roll=0.0,
        max_roll=40.0,
        heading_jitter=0.0,
        noise=0.018,
    ).items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=default)
    a = parser.parse_args()
    if min(a.steps, a.interval, a.batch, a.val_batch, a.model_updates, a.lr) <= 0:
        parser.error(
            "steps, intervals, batch sizes, model updates and learning rate must be positive"
        )
    if not 1 <= a.horizon <= task.N or min(a.warmup, a.noise) < 0:
        parser.error("invalid imagination horizon, warmup or exploration noise")
    if not 0 < a.height_min <= a.height or not 0 <= a.domain_min <= a.domain:
        parser.error("invalid height or domain range")
    if not 0 <= a.min_roll <= a.max_roll <= 90 or not 0 <= a.heading_jitter <= 180:
        parser.error("invalid roll or heading bounds in degrees")
    run(a)


if __name__ == "__main__":
    main()
