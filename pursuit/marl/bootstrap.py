"""Controlled ablation: add only an imagined lambda-return critic to frozen-model MA-BPTT."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import optax

from pursuit import flight, learning

from . import common as c
from . import imagine, online, paired, real, report, world
from .extended import SUITES, TEST_KEY, N, scenes


def build(cfg, model, tables):
    p = cfg["mabptt"]
    horizon = p["horizon"]
    schedule = optax.cosine_decay_schedule(p["lr"], cfg["updates"], alpha=0.1)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(schedule, eps=1e-5))
    value_opt = optax.chain(
        optax.clip_by_global_norm(0.5), optax.adam(cfg["online"]["value_lr"], eps=1e-5)
    )

    def init(seed, actor):
        critic = c.network(jax.random.key(seed + 5000), [3 * c.OBS + 4, 128, 128, 1], 0.1)
        return actor, opt.init(actor), critic, value_opt.init(critic)

    @jax.jit
    def update(params, key):
        actor, state, critic, vst = params
        a, b, _ = jax.random.split(key, 3)
        scene = c.train_scene(a, cfg["batch"])
        noise = c.STD * jax.random.normal(b, (c.H, cfg["batch"], 3, 3))
        x0 = imagine.initial(scene, tables)

        def objective(net):
            reward, features, term = imagine.rollout(
                net, model, scene, x0, noise, horizon, critic=critic
            )
            loss = -reward.mean() - term.mean() / horizon
            return loss, (reward, features, term.mean())

        (loss, (reward, features, value)), grad = jax.value_and_grad(objective, has_aux=True)(actor)
        change, state = opt.update(grad, state)
        actor = optax.apply_updates(actor, change)
        features = jax.lax.stop_gradient(features)
        targets = online.lambda_returns(
            reward, c.apply(critic, features)[..., 0], cfg["online"]["lambda"]
        )

        def fit(carry, _):
            def value_loss(w):
                return optax.huber_loss(c.apply(w, features)[..., 0], targets).mean()

            weights, vst = carry
            error, vg = jax.value_and_grad(value_loss)(weights)
            delta, vst = value_opt.update(vg, vst)
            return (optax.apply_updates(weights, delta), vst), error

        (critic, vst), errors = jax.lax.scan(
            fit, (critic, vst), None, length=cfg["online"]["value_epochs"]
        )
        stats = dict(reward=reward.mean(), grad=optax.global_norm(grad))
        stats.update({"actor/loss": loss, "critic/loss": errors.mean(), "window/bootstrap": value})
        return (actor, state, critic, vst), stats

    return init, update


def evaluate(args, cfg):
    """A separate real benchmark; never substitute these seeds in the main comparison."""
    low, meta = learning.read(world.LOW)
    cases = {s: scenes(s) for s in SUITES}

    @jax.jit
    def run(net, scene):
        noise = jnp.zeros((c.H, N, 3, 3))
        reward, ticks = real.episode(low, meta["tables"], net, scene, noise, "test")
        return dict(smooth=reward, **flight.summary(ticks))

    rows = []
    arrays = []
    for seed in cfg["seeds"]:
        folder = args.root / "mabptt-value" / str(seed)
        log = report.validation(folder / "validation.csv")
        best = max(log, key=lambda x: x["val/score"])
        with np.load(folder / "best.npz", allow_pickle=False) as weights:
            assert (
                int(weights["step"]) == best["step"]
                and float(weights["result"]) == best["val/score"]
            )
        agent = c.read(folder / "best.npz")
        measured = [jax.device_get(run(agent, x)) for x in cases.values()]
        merged = jax.tree.map(lambda *x: np.concatenate(x), *measured[:3])
        rows.append(
            dict(
                seed=seed,
                step=int(best["step"]),
                total_s=log[-1]["total_s"],
                sha256=paired.digest(folder / "best.npz"),
                critic=paired.digest(folder / "critic.npz"),
                primary=report.aggregate(merged),
                **{s: report.aggregate(v) for s, v in zip(SUITES, measured)},
            )
        )
        arrays.append(jax.tree.map(lambda *x: np.stack(x), *measured))
        print(seed, rows[-1]["primary"], flush=True)
    result = dict(
        seed=TEST_KEY,
        suites=SUITES,
        count=N,
        rows=rows,
        frozen_sha256=paired.digest(args.world / "best.npz"),
    )
    (args.output / "value-results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        args.output / "value-episodes.npz", **jax.tree.map(lambda *x: np.stack(x), *arrays)
    )
