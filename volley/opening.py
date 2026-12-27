"""Improve first-crossing height with an additional PPO policy for the opening shot."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import evaluate, plant, ppo, rally, rules, train
from .storage import Log, write

TASK = "juggle"


def factory(args, p, low, court):
    start, learn = ppo.learner(args.steps, args.epochs, args.lr)

    @jax.jit
    def update(weights, opts, base, key, i):
        a, b = jax.random.split(key)
        sigma = 0.06 + 0.34 * (1 - i / args.steps)
        s, w, batch, trace = rally.play(
            TASK,
            p,
            low,
            base,
            base,
            a,
            args.batch,
            rally.LEVELS["breeze"],
            sigma,
            0,
            args.frames,
            record=True,
            opening=(weights[0], court),
        )
        h = evaluate.per_episode(TASK, s, w, trace)["first_height"]
        good = h > 4.0
        reward = (0.30 * s.pay[:, 0] + 8.0 * good + 2.0 * j.minimum(h - 4.0, 0.4) + s.highs) / 10.0
        # Exactly one decision gets the reward. Later shots use the frozen pair.
        data = jax.tree.map(lambda x: x[:1], batch)._replace(reward=reward[None])
        weights, opts, stats = learn(weights, opts, data, sigma, b)
        return (
            weights,
            opts,
            dict(**stats, sigma=sigma, first=j.mean(good), height=j.mean(h), reward=j.mean(reward)),
        )

    def full(base, actor, opener, key, n, level):
        s, w, _, trace = rally.play(
            TASK,
            p,
            low,
            base,
            base,
            key,
            n,
            level,
            0.0,
            0,
            rules.HORIZON[TASK],
            record=True,
            train=False,
            opening=(actor, opener),
        )
        d = evaluate.per_episode(TASK, s, w, trace)
        return dict(**d, first=d["first_height"] > 4.0)

    @jax.jit
    def validate(base, actor):
        d = full(
            base, actor, court, jax.random.key(train.VALID), args.validate, rally.LEVELS["nominal"]
        )
        stats = {
            k: j.mean(d[k])
            for k in ("strict", "first", "high", "survive", "reward", "first_height")
        }
        return dict(**stats, score=stats["strict"] + 0.001 * stats["reward"])

    @jax.jit
    def test(base, actor, opener, level):
        return full(base, actor, opener, jax.random.key(evaluate.EVAL_KEY), args.episodes, level)

    return start, update, validate, test


def run(args):
    d = args.source / "skill"
    c = args.source / "court"
    p = plant.load_vehicle(d / "vehicle.toml", d / "controller.toml")
    low = ppo.load(d / "best.npz")
    court = ppo.load(c / "best.npz")
    refs = dict(low=evaluate.verified(d)[0]["sha256"], court=evaluate.verified(c)[0]["sha256"])
    start, update, validate, test = factory(args, p, low, court)
    reports = {}
    rows = []
    values = []
    for seed in args.seed:
        base_path = evaluate.folder(args.source, TASK, "large", seed)
        base_ref, _ = evaluate.verified(base_path)
        base = ppo.load(base_path / "best.npz")
        out = evaluate.folder(args.source if args.test_only else args.output, TASK, "opening", seed)
        if not args.test_only:
            log = Log(out)
            key = jax.random.fold_in(jax.random.key(seed), 4186)
            a, b = jax.random.split(key)
            weights, opts = start(
                ppo.init(a, rally.OBS, 4, gain=0.02), ppo.init(b, rally.STATE, 1, hidden=96)
            )
            log.validate(0, weights[0], validate(base, weights[0]))
            for i in range(1, args.steps + 1):
                weights, opts, stats = update(weights, opts, base, jax.random.fold_in(key, i), i)
                if i == 1 or i % 4 == 0:
                    log.record("train", stats, i)
                if i % args.interval == 0 or i == args.steps:
                    log.validate(i, weights[0], validate(base, weights[0]))
            cfg = vars(args).copy()
            cfg["seed"] = seed
            log.finish(
                **cfg,
                **refs,
                task=TASK,
                base=base_ref["sha256"],
                validation_key=train.VALID,
                env_frames=args.batch * args.frames * args.steps,
                drone_steps=args.batch * args.frames * args.steps * 10,
            )
        cfg, best = evaluate.verified(out)
        if (
            cfg["base"] != base_ref["sha256"]
            or cfg["seed"] != seed
            or base_ref["low"] != refs["low"]
            or any(cfg[k] != v for k, v in refs.items())
        ):
            raise ValueError("Opening weights do not match the team or low-level skills")
        actor = ppo.load(out / "best.npz")
        reports[str(seed)] = dict(sha256=cfg["sha256"], validation=best)
        for name, high, residual in (
            ("original", base, low),
            ("swap", base, court),
            ("upper", actor, low),
            ("opened", actor, court),
        ):
            for cond in ("nominal", "gust"):
                values.append(jax.device_get(test(base, high, residual, evaluate.LEVELS[cond])))
                rows.append(
                    dict(
                        seed=seed,
                        method=name,
                        condition=cond,
                        **evaluate.describe(TASK, values[-1]),
                    )
                )
    dest = args.output / "test"
    dest.mkdir(parents=True, exist_ok=True)
    write(
        dest / "opening.json",
        dict(n=args.episodes, key=evaluate.EVAL_KEY, selection=reports, rows=rows),
    )
    np.savez_compressed(
        dest / "opening.npz", **{k: np.stack([v[k] for v in values]) for k in values[0]}
    )
    for row in rows:
        if row["condition"] == "nominal":
            print(
                row["seed"],
                row["method"],
                "first",
                row["first"],
                "strict",
                row["strict"],
                "high",
                row["high"],
                flush=True,
            )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/improved"))
    parser.add_argument("--seed", type=int, nargs="+", default=list(evaluate.SEEDS))
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--interval", type=int, default=8)
    parser.add_argument("--validate", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    if (
        min(args.batch, args.steps, args.validate, args.episodes, args.interval, args.epochs) < 1
        or args.frames % 4
        or not 160 <= args.frames <= rules.HORIZON[TASK]
    ):
        parser.error("positive lengths and frames divisible by 4 from 160 to 1600 required")
    run(args)


if __name__ == "__main__":
    main()
