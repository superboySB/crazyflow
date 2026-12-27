"""MA-BPTT control on the two-touch attack.

Each skill interval is a measured Crazyflow transition. The model sees a
single vehicle and its ball context. Both aircraft call the same network.
The actor sees neither the domain parameters nor the critic's extra features.
"""

from argparse import ArgumentParser
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from . import plant, ppo, rally, train
from .storage import Log, digest, write

WIDTH = 9 + 7 + 2 + 5 + 6
OUTPUT = 9 + 7 + 5 + 1
SCALE = j.array([0.4, 0.4, 0.3, 0.5, 0.5, 0.55, 0.18, 0.18, 0.12])
BALL_SCALE = j.array([1.1, 1.2, 0.2, 0.12, 0.15, 0.23, 0.22])
BALL_MEAN = j.array([0.0, 0.0, 0.18, 0.0, 0.5, -0.67, 0.0])


class Trial(NamedTuple):
    start: jax.Array
    second: jax.Array
    actions: jax.Array
    reward: jax.Array
    events: jax.Array
    domain: jax.Array


def split(data, index):
    return jax.tree.map(lambda x: x[index], data)


def collect(task_params, low, actor, key, n, frames, sigma):
    state, world, batch, _ = rally.play(
        "attack", task_params, low, actor, actor, key, n, rally.LEVELS["breeze"], sigma, 0, frames
    )
    domain = (world.domain - j.array([1.0, 1.0, 0.0, 0.0, 0.0])) / j.array(
        [0.025, 0.06, 0.16, 0.16, 0.10]
    )
    restitution = j.repeat((world.restitution[:, None] - 0.8) / 0.012, 2, axis=1)
    domain = j.concatenate((domain, restitution), -1)
    events = j.stack(
        (batch.valid[1], state.count == 2, state.crosses > 0, state.downward, state.target), 1
    ).astype(j.float32)
    return Trial(
        batch.state[0],
        batch.state[1],
        batch.pre[:2].swapaxes(0, 1),
        batch.reward[:2].T,
        events,
        domain,
    )


def bodies(state):
    waiting = j.concatenate((state[:, 9:12], state[:, 23:]), -1)
    return j.stack((state[:, :9], waiting), 1)


def apply(net, state, raw, domain):
    """Per-body prediction; a waiting body only knows where/when the ball arrives."""
    n = state.shape[0]
    agent = bodies(state)
    posvel = (agent - j.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])) / SCALE
    active = j.broadcast_to(j.array([1.0, 0.0])[None, :, None], (n, 2, 1))
    ball = j.concatenate((state[:, 12:19], state[:, 19:21]), -1)
    context = j.repeat(ball[:, None, :], 2, axis=1)
    action = j.tanh(raw)
    # The height command affects the duration of the skill for both agents.
    cmd = j.concatenate(
        (active * action[:, None, :3], j.repeat(action[:, None, 3:], 2, axis=1), active), -1
    )
    features = j.concatenate((posvel, context, cmd, domain), -1)
    return ppo.mlp(net, features)


def transition(net, s, raw, domain):
    pred = apply(net, s, raw, domain)
    aircraft = pred[:, :, :9] * SCALE + j.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    active = pred[:, 0]
    ball = BALL_MEAN + BALL_SCALE * active[:, 9:16]
    role = j.broadcast_to(j.array([0.0, 1.0, 0.0]), s[:, 19:22].shape)
    center = j.concatenate(
        (
            aircraft[:, 1],
            aircraft[:, 0, :3],
            ball,
            role,
            (s[:, 18:19] + 1.0) / 16.0,
            aircraft[:, 0, 3:],
        ),
        -1,
    )
    return center, active[:, 16:21], active[:, 21]


def expected(first, second):
    """The measured return is 5 per hit, crossing, spike and target plus other terms."""
    center, l1, d1 = first
    _, l2, d2 = second
    p1 = jax.nn.sigmoid(l1[:, 0])
    r1 = 5.0 * p1 + d1
    r2 = 5.0 * jax.nn.sigmoid(l2[:, 1:]).sum(-1) + d2 * 2.0 - 10.0
    return r1 + p1 * r2


def imagine(net, actor, start, domain, eps, *, detach=False):
    raw = ppo.mlp(actor, start[:, : rally.OBS]) + eps[:, 0]
    first = transition(net, start, raw, domain)
    state = first[0]
    if detach:
        state = jax.lax.stop_gradient(state)
    second = transition(
        net, state, ppo.mlp(actor, state[:, : rally.OBS]) + eps[:, 1], domain[:, ::-1]
    )
    return expected(first, second)


def fitted(net, data):
    first = transition(net, data.start, data.actions[:, 0], data.domain)
    second = transition(net, data.second, data.actions[:, 1], data.domain[:, ::-1])
    return first, second


def loss(net, data):
    first, second = fitted(net, data)
    present = data.events[:, 0]
    observed = data.second

    def valid(v):
        return (v * present).sum() / j.maximum(1, present.sum())

    a = (bodies(first[0]) - bodies(observed)) / SCALE
    ball = (first[0][:, 12:19] - observed[:, 12:19]) / BALL_SCALE
    state = valid((a**2).mean((1, 2)) + (ball**2).mean(1))
    event = optax.sigmoid_binary_cross_entropy(first[1][:, 0], present).mean()
    event += valid(
        optax.sigmoid_binary_cross_entropy(second[1][:, 1:], data.events[:, 1:]).mean(-1)
    )
    dense0 = data.reward[:, 0] - 5.0 * present
    dense1 = (data.reward[:, 1] - 5.0 * data.events[:, 1:].sum(1) + 10.0) / 2.0
    value = optax.huber_loss(first[2], dense0).mean() + valid(optax.huber_loss(second[2], dense1))
    return state + event + 0.2 * value


def diagnose(net, actor, data):
    first, second = fitted(net, data)
    valid = data.events[:, 0]
    body_error = bodies(first[0])[:, :, :3] - bodies(data.second)[:, :, :3]
    ball_error = first[0][:, 12:15] - data.second[:, 12:15]

    def rmse(v):
        return j.sqrt(
            (valid * (v.reshape((len(valid), -1)) ** 2).mean(-1)).sum() / j.maximum(1, valid.sum())
        )

    teacher = expected(first, second)
    real = data.reward.sum(1)
    return dict(
        body_m=rmse(body_error),
        intercept_m=rmse(ball_error),
        valid=valid.mean(),
        turn_brier=((jax.nn.sigmoid(first[1][:, 0]) - valid) ** 2).mean(),
        reward_mae=j.abs(teacher - real).mean(),
        reward_bias=(teacher - real).mean(),
        aim_brier=(((jax.nn.sigmoid(second[1][:, 4]) - data.events[:, 4]) ** 2) * valid).sum()
        / j.maximum(1, valid.sum()),
    )


def compare(net, actor, data):
    assumed = imagine(net, actor, data.start, data.domain, j.zeros_like(data.actions))
    real = data.reward.sum(1)
    return dict(
        **diagnose(net, actor, data),
        closed_reward_mae=j.abs(assumed - real).mean(),
        closed_reward_bias=(assumed - real).mean(),
        actual=real.mean(),
        forecast=assumed.mean(),
    )


def run(args):
    p = plant.load_vehicle(args.skill / "vehicle.toml", args.skill / "controller.toml")
    low = ppo.load(args.skill / "best.npz")
    sampler = jax.jit(
        lambda actor, key, sigma: collect(p, low, actor, key, args.batch, args.frames, sigma)
    )
    # Identical actor initialization, validation key, conditions, cutoff and scoring as MAPPO.
    init, _, validate = train.factory("attack", args, p, low)
    fit = ppo.tx(0.002, args.fit_steps)
    policy = ppo.tx(args.lr, args.steps - args.collect)
    inspect = jax.jit(diagnose)

    @jax.jit
    def model_update(data, model, state, key):
        take = jax.random.randint(key, (args.fit_batch,), 0, len(data.start))
        current = split(data, take)
        objective, g = jax.value_and_grad(loss)(model, current)
        delta, state = fit.update(g, state)
        return optax.apply_updates(model, delta), state, objective

    @jax.jit
    def actor_update(start, context, model, actor, opt, key, i):
        pick, noise = jax.random.split(key)
        indices = jax.random.randint(pick, (args.batch,), 0, len(start))
        sigma = 0.055 + args.noise * (1.0 - i / args.steps)
        eps = sigma * jax.random.normal(noise, (2, args.batch, 4)).swapaxes(0, 1)

        def objective(a):
            score = imagine(model, a, start[indices], context[indices], eps, detach=args.detach)
            return -score.mean() / 10.0

        neg, g = jax.value_and_grad(objective)(actor)
        delta, opt = policy.update(g, opt)
        return (
            optax.apply_updates(actor, delta),
            opt,
            dict(forecast=-10 * neg, gradient=optax.global_norm(g), sigma=sigma),
        )

    for seed in args.seed:
        log = Log(args.output / "attack" / str(seed))
        key = jax.random.key(seed)
        actor = init(key)[0][0]
        log.validate(0, actor, validate(actor))
        batches = []
        t = log.history[0]["seconds"]
        for i in range(1, args.collect + 1):
            a, _ = jax.random.split(jax.random.fold_in(key, i))
            batches.append(sampler(actor, a, 0.35 + 0.1 * (i % 5)))
        pool = jax.tree.map(lambda *a: j.concatenate(a), *batches)
        jax.block_until_ready(pool)
        del batches
        import time

        collected = time.perf_counter() - log.start
        n = (args.collect - max(1, args.collect // 8)) * args.batch
        data = split(pool, slice(None, n))
        holdout = split(pool, slice(n, None))
        net = ppo.init(jax.random.key(seed + 450), WIDTH, OUTPUT, hidden=128, gain=0.45)
        state = fit.init(net)
        for i in range(1, args.fit_steps + 1):
            net, state, error = model_update(
                data, net, state, jax.random.fold_in(jax.random.key(seed + 123), i)
            )
            if i == 1 or i % 32 == 0:
                log.record("model", dict(loss=error), i)
        net = jax.tree.map(jax.lax.stop_gradient, net)
        report = log.record("holdout", inspect(net, actor, holdout), args.fit_steps)
        ppo.save(log.path / "world.npz", net)
        report.update(
            train=n,
            holdout=len(holdout.start),
            collect_seconds=collected - t,
            fit_seconds=time.perf_counter() - log.start - collected,
        )
        write(log.path / "model.json", report)
        print(log.path, report, flush=True)
        opt = policy.init(actor)
        for i in range(args.collect + 1, args.steps + 1):
            a, _ = jax.random.split(jax.random.fold_in(key, i))
            actor, opt, stats = actor_update(data.start, data.domain, net, actor, opt, a, i)
            if i == args.collect + 1 or i % 4 == 0:
                log.record("train", stats, i)
            if i % args.interval == 0 or i == args.steps:
                log.validate(i, actor, validate(actor))
        cfg = vars(args).copy()
        cfg.update(
            seed=seed,
            task="attack",
            validation_key=train.VALID,
            low=digest(args.skill / "best.npz"),
            world=digest(log.path / "world.npz"),
            env_frames=args.batch * args.collect * args.frames,
            drone_steps=args.batch * args.collect * args.frames * 10,
            imagined=(args.steps - args.collect) * args.batch,
        )
        log.finish(**cfg)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--skill", type=Path, default=Path("release/skill"))
    parser.add_argument("--output", type=Path, default=Path("outputs/ma"))
    parser.add_argument("--seed", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--interval", type=int, default=32)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument(
        "--detach",
        action="store_true",
        help="Stop the predicted handoff state gradient. Keep the forward pass.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--frames", type=int, default=400)
    parser.add_argument("--validate", type=int, default=512)
    parser.add_argument("--collect", type=int, default=16)
    parser.add_argument("--fit-steps", type=int, default=4096)
    parser.add_argument("--fit-batch", type=int, default=4096)
    parser.add_argument("--noise", type=float, default=0.32)
    parser.add_argument("--lr", type=float, default=0.0015)
    args = parser.parse_args()
    if (
        not (2 <= args.collect < args.interval <= args.steps)
        or min(args.batch, args.validate, args.frames, args.fit_batch, args.fit_steps) < 1
        or args.frames % 4
    ):
        parser.error(
            "2 <= collect < interval <= steps, positive lengths and frames divisible by four"
        )
    run(args)


if __name__ == "__main__":
    main()
