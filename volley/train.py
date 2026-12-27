"""Multi-agent PPO on Crazyflow rallies with shared low-level actuation."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as j

from . import plant, ppo, rally, rules
from .storage import Log, digest

VALID = 51473
DEFAULT_FRAMES = {"juggle": 744, "attack": 400, "duel": 536}


def level(pct):
    return tuple(x * pct for x in rally.LEVELS["breeze"])


def factory(task, args, p, low):
    k = {"duel": 0.01, "attack": 0.1, "juggle": 0.1}[task]
    start, learn = ppo.learner(args.steps, args.epochs, args.lr, lam=0.97)

    def init(key):
        a, c = jax.random.split(key)
        return start(ppo.init(a, rally.OBS, 4, gain=0.02), ppo.init(c, rally.STATE, 1, hidden=96))

    @jax.jit
    def update(weights, opts, opponent, key, i):
        a, b = jax.random.split(key)
        progress = i / args.steps
        sigma = 0.055 + args.noise * (1.0 - progress)
        s, w, batch, _ = rally.play(
            task,
            p,
            low,
            weights[0],
            opponent,
            a,
            args.batch,
            level(args.variation),
            sigma,
            3,
            args.frames,
        )
        batch = batch._replace(reward=k * batch.reward)
        wts, opts, loss = learn(weights, opts, batch, sigma, b)
        scores = jax.tree.map(j.mean, rally.metrics(task, s, w))
        return wts, opts, dict(**scores, **loss, sigma=sigma, decisions=batch.valid.sum())

    @jax.jit
    def validate(actor):
        s, w, _, _ = rally.play(
            task,
            p,
            low,
            actor,
            actor,
            jax.random.key(VALID),
            args.validate,
            rally.LEVELS["nominal"],
            0.0,
            4,
            rules.HORIZON[task],
            train=False,
        )
        metric = jax.tree.map(j.mean, rally.metrics(task, s, w))
        if task == "attack":
            score = metric["target"] + 0.05 * metric["down"] - 0.01 * metric["error"]
        elif task == "juggle":
            score = metric["high"] + metric["survive"] + 0.01 * metric["reward"]
        else:
            score = metric["net"] + 0.0001 * metric["reward"]
        return dict(**metric, score=score)

    return init, update, validate


def train(args):
    skill = args.skill
    p = plant.load_vehicle(skill / "vehicle.toml", skill / "controller.toml")
    low = ppo.load(skill / "best.npz")
    init, update, validate = factory(args.task, args, p, low)
    for seed in args.seed:
        key = jax.random.key(seed)
        log = Log(args.output / args.task / str(seed))
        weights, opts = init(key)
        opponent = weights[0]
        log.validate(0, weights[0], validate(weights[0]))
        for i in range(1, args.steps + 1):
            weights, opts, stats = update(weights, opts, opponent, jax.random.fold_in(key, i), i)
            if args.task == "duel" and i % args.refresh == 0:
                opponent = weights[0]
            if i == 1 or i % 4 == 0:
                log.record("train", stats, i)
            if i % args.interval == 0 or i == args.steps:
                log.validate(i, weights[0], validate(weights[0]))
        cfg = vars(args).copy()
        cfg["seed"] = seed
        log.finish(
            **cfg,
            validation_key=VALID,
            low=digest(skill / "best.npz"),
            env_frames=args.batch * args.steps * args.frames,
            drone_steps=args.batch * args.steps * args.frames * 10,
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(rules.ANCHORS))
    parser.add_argument("--skill", type=Path, default=Path("release/skill"))
    parser.add_argument("--output", type=Path, default=Path("outputs/team"))
    parser.add_argument("--seed", nargs="+", type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--interval", type=int, default=32)
    parser.add_argument("--validate", type=int, default=512)
    parser.add_argument("--refresh", type=int, default=24)
    parser.add_argument("--variation", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--noise", type=float, default=0.32)
    args = parser.parse_args()
    args.frames = args.frames or DEFAULT_FRAMES[args.task]
    if (
        min(
            args.steps,
            args.epochs,
            args.interval,
            args.refresh,
            args.frames,
            args.validate,
            args.batch,
        )
        < 1
        or args.frames % 4
        or args.frames > rules.HORIZON[args.task]
        or args.batch % 2
        or args.validate % 2
    ):
        parser.error(
            "positive lengths, even batch and validation, in-range horizon and divisible by four"
        )
    train(args)


if __name__ == "__main__":
    main()
