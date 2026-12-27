"""Train the shared low-level PPO policy from scratch on randomized contact goals."""

import shutil
from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as j

from . import plant as cf
from . import policy as pi
from . import ppo
from .storage import Log

STEPS = pi.WINDOW // pi.HOLD


def sample(p, key, n, court):
    r = jax.random.uniform(key, (n, 26), minval=-1.0, maxval=1.0)
    normal = pi.unit(j.concatenate((0.74 * r[:, :2], j.ones((n, 1))), -1))
    vn = 1.28 + 1.84 * r[:, 2:3]
    xyz = j.array([2.0, 0.0, 2.0]) + r[:, 3:6]
    delta = r[:, 6:9] * j.array([0.32, 0.32, 0.24]) + 0.17 * vn * normal
    target = j.concatenate((xyz + delta, normal, vn), -1)
    rpy = r[:, 9:12] * j.array([0.32, 0.32, j.pi])
    x = cf.initialize(p, xyz, rpy, r[:, 12:15] * 0.5 + 0.7 * delta, r[:, 15:18] * 0.22)
    domain = j.array([1.0, 1.0, 0.0, 0.0, 0.0]) + r[:, 18:23] * j.array(
        [0.035, 0.065, 0.20, 0.20, 0.12]
    )
    # A subset starts on the first drop with fewer than 600 milliseconds to act.
    duration = pi.WINDOW * cf.DT - 0.10 * j.maximum(0.0, r[:, 23:24])
    if court:
        # VolleyBots initial drops, long exchanges and inclined spikes.
        serve = r[:, 24:25] < -0.2
        lean = j.where(serve, 0.43, 0.85) * j.sqrt((r[:, 0:1] + 1) * 0.5)
        normal = j.concatenate(
            (lean * j.cos(j.pi * r[:, 1:2]), lean * j.sin(j.pi * r[:, 1:2]), j.sqrt(1 - lean**2)),
            -1,
        )
        vn = 1.62 + 1.38 * r[:, 2:3]
        setup = 0.185 * vn * normal + r[:, 6:9] * j.array([0.25, 0.25, 0.15])
        setup = j.where(
            serve, -0.15 * normal + j.array([0.0, 0.0, 1.0]) * (0.37 + 0.24 * r[:, 6:7]), setup
        )
        target = j.concatenate((xyz + setup, normal, vn), -1)
        vel = j.where(serve, 0.0, r[:, 12:15] * 0.44 + setup * 0.53)
        x = cf.initialize(p, xyz, rpy, vel, j.where(serve, 0.0, r[:, 15:18] * 0.13))
        duration = j.where(serve, 0.535 + 0.067 * r[:, 23:24], 0.6)
    return x, domain, target, duration


def rollout(p, params, key, n, sigma, court):
    a, b = jax.random.split(key)
    x, domain, goal, t = sample(p, a, n, court)
    eps = sigma * jax.random.normal(b, (STEPS, n, 3))

    def step(x, i):
        rem = t - i * pi.HOLD * cf.DT
        obs, _, _ = pi.guide(p, x, goal, rem)
        mean = ppo.mlp(params, obs)
        raw = mean + eps[i]

        def inner(k, x):
            time = rem - k * cf.DT
            _, tilt, force = pi.guide(p, x, goal, time)
            state = cf.advance(p, domain, x, pi.command(tilt, force, raw))
            return j.where(time > 0.005, state, x)

        x = jax.lax.fori_loop(0, pi.HOLD, inner, x)
        active = rem[:, 0] > 0.005
        return x, (obs, mean, raw, active)

    y, (obs, mean, raw, valid) = jax.lax.scan(step, x, j.arange(STEPS))
    direction = cf.axes(y)[..., 2]
    position = pi.norm(goal[:, :3] - y[:, :3])[:, 0]
    tilt = pi.norm(goal[:, 3:6] - direction)[:, 0]
    speed = j.abs(goal[:, 6] - pi.dot(y[:, 7:10], direction)[:, 0])
    good = (position < 0.12) & (speed < 0.2) & (tilt < 0.025)
    error = 5 * position + 10 * tilt + speed
    final = -j.log(0.035 + error)
    last = valid & ~j.concatenate((valid[1:], j.zeros_like(valid[:1])), 0)
    batch = ppo.Batch(obs, obs, raw, mean, valid, last * final)
    return batch, dict(
        position=position.mean(),
        tilt=tilt.mean(),
        speed=speed.mean(),
        close=good.mean(),
        score=-error.mean(),
    )


def train(args):
    p = cf.load_vehicle(args.model_params, args.controller_params)
    log = Log(args.output)
    shutil.copyfile(args.model_params, args.output / "vehicle.toml")
    shutil.copyfile(args.controller_params, args.output / "controller.toml")
    key = jax.random.key(args.seed)
    start, update = ppo.learner(args.steps, args.epochs, args.lr, lam=0.98, mini=4)
    weights, optimizer = start(
        ppo.init(key, pi.DIM, 3, gain=0.003),
        ppo.init(jax.random.fold_in(key, 5), pi.DIM, 1, hidden=96),
    )

    @jax.jit
    def step(w, opt, key, i):
        a, b = jax.random.split(key)
        sigma = 0.025 + 0.175 * (1 - i / args.steps)
        batch, stats = rollout(p, w[0], a, args.batch, sigma, args.court)
        w, opt, info = update(w, opt, batch, sigma, b)
        return w, opt, dict(**stats, **info, sigma=sigma)

    @jax.jit
    def validate(actor):
        return rollout(p, actor, jax.random.key(825351), args.batch, 0.0, args.court)[1]

    log.validate(0, weights[0], validate(weights[0]))
    for i in range(1, args.steps + 1):
        weights, optimizer, stats = step(weights, optimizer, jax.random.fold_in(key, i), i)
        if i == 1 or i % 8 == 0:
            log.record("train", stats, i)
        if i in (1, 5, 20, 50) or i % args.interval == 0 or i == args.steps:
            log.validate(i, weights[0], validate(weights[0]))
    log.finish(**vars(args), max_steps_per_trial=pi.WINDOW, validation_key=825351)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-params", type=Path, default=Path("config/vehicle.toml"))
    parser.add_argument("--controller-params", type=Path, default=Path("config/controller.toml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/skill"))
    parser.add_argument("--court", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=3072)
    parser.add_argument("--interval", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if args.batch % 4 or min(args.batch, args.steps, args.epochs, args.interval) < 1:
        parser.error("use a positive batch divisible by four and positive training lengths")
    train(args)


if __name__ == "__main__":
    main()
