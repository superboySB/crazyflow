"""Paired-seed optimization with validation only on the 500 Hz simulator."""

import json
import shutil
import time
from functools import partial

import jax
import jax.numpy as j
import numpy as np
import optax

from . import network as nn
from . import task
from .model import H

SEEDS = (1103, 1511, 2309, 3001, 4793)
VALID_KEY = 538417
EPOCHS = 4
MINIBATCHES = 4
PPO = ("mappo", "mappo_wm", "mappo_wm_long")


def make_net(key):
    return nn.init(key, (14, 32, 32, 2), 0.02)


def gae(r, v):
    nxt = j.concatenate([v[1:], j.zeros_like(v[:1])])
    delta = r + task.GAMMA * nxt - v

    def back(a, d):
        a = d + task.GAMMA * 0.95 * a
        return a, a

    return jax.lax.scan(back, j.zeros_like(r[0]), delta, reverse=True)[1]


def surrogate(net, sigma, obs, old, z, adv):
    new = nn.apply(net, obs)
    log_ratio = j.sum((z - old) ** 2 - (z - new) ** 2, -1) / (2 * sigma**2)
    ratio = j.exp(j.clip(log_ratio, -25, 25))
    return -j.minimum(ratio * adv[:, None], j.clip(ratio, 0.8, 1.2) * adv[:, None]).mean()


def optimizer(lr, steps):
    return optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.08), eps=1e-5),
    )


def init(key, name, actor, critic):
    net = make_net(key)
    val = nn.init(jax.random.fold_in(key, 56), (115, 64, 64, 1))
    if name in PPO:
        return net, actor.init(net), val, critic.init(val)
    return net, actor.init(net)


def mappo(state, s, noise, sigma, key, actor, critic, model):
    net, _, val, _ = state
    obs, mean, z, full, r = (
        task.fly(net, s, noise) if model is None else task.imagine(net, model, s, noise, ppo=True)
    )
    v = nn.apply(val, full)[..., 0]
    advantage = gae(r * 0.2, v)
    target = v + advantage
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-6)
    flat = tuple(a.reshape((-1, *a.shape[2:])) for a in (obs, mean, z, advantage, full, target))

    def update(state, idx):
        pi, opt_pi, vf, opt_v = state
        o, m, u, a, x, y = (v[idx] for v in flat)
        g = jax.grad(surrogate)(pi, sigma, o, m, u, a)
        updates, opt_pi = actor.update(g, opt_pi, pi)
        pi = optax.apply_updates(pi, updates)

        def vloss(param):
            return j.mean((nn.apply(param, x)[..., 0] - y) ** 2)

        dv = jax.grad(vloss)(vf)
        uv, opt_v = critic.update(dv, opt_v, vf)
        return (pi, opt_pi, optax.apply_updates(vf, uv), opt_v), None

    order = jax.vmap(lambda k: jax.random.permutation(k, r.size))(jax.random.split(key, EPOCHS))
    state, _ = jax.lax.scan(update, state, order.reshape((EPOCHS * MINIBATCHES, -1)))
    return state, r.sum(0).mean()


def mabptt(state, s, noise, actor, model):
    def objective(net):
        r = task.imagine(net, model, s, noise)
        return -j.mean(r * task.GAMMA ** j.arange(H)[:, None]), r.sum(0).mean()

    net, opt_state = state
    (_, score), g = jax.value_and_grad(objective, has_aux=True)(net)
    diff, opt_state = actor.update(g, opt_state, net)
    return (optax.apply_updates(net, diff), opt_state), score


def validation_batch(count, valid):
    # Explicit scene axis for every seed, even when the worlds have identical values.
    shared = task.scene(jax.random.key(VALID_KEY), valid)
    return jax.tree.map(lambda x: j.broadcast_to(x, (count, *x.shape)), shared)


@jax.jit
def validate(nets, scenes):
    return jax.vmap(lambda n, s: jax.tree.map(j.mean, task.evaluate(n, s)))(nets, scenes)


def train(out, model_dir, name, steps=800, batch=128, interval=40, valid=128, seeds=SEEDS, lr=None):
    root = out / name
    root.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    keys = jax.vmap(jax.random.key)(j.array(seeds))
    if name in PPO:
        lr = lr or 0.00035
        actor = optimizer(lr, steps * EPOCHS * MINIBATCHES)
        critic = optimizer(0.001, steps * EPOCHS * MINIBATCHES)
    else:
        lr = lr or 0.002
        actor = optimizer(lr, steps)
        critic = None
    model = None
    overhead = 0.0
    if name != "mappo":
        model = nn.load(model_dir / "best.npz")
        overhead = json.loads((model_dir / "metrics.json").read_text())["total_s"]
    # Extra, separately reported run. Lock the cutoff to the actual full simulator job.
    cutoff = None
    if name == "mabptt_time":
        base_history = json.loads((out / "mappo" / "history.json").read_text())
        cutoff = base_history[-1]["elapsed_s"]
    cfg = dict(
        steps=steps,
        batch=batch,
        interval=interval,
        valid=valid,
        seeds=seeds,
        lr=lr,
        method=name,
        valid_key=VALID_KEY,
        model_s=overhead,
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
    )
    if cutoff is not None:
        cfg["cutoff_s"] = cutoff
    nn.report(root / "config.json", cfg)
    logs = [nn.Logger(root / str(seed)) for seed in seeds]
    states = jax.vmap(partial(init, name=name, actor=actor, critic=critic))(keys)
    test_scenes = validation_batch(len(seeds), valid)

    def train_one(state, key, i):
        k1, k2, k3 = jax.random.split(jax.random.fold_in(key, i), 3)
        s = task.scene(k1, batch)
        sigma = 0.08 + 0.29 * (1 - (i - 1) / steps)
        noise = jax.random.normal(k2, (H, *s.start.shape)) * sigma
        if name in PPO:
            return mappo(state, s, noise, sigma, k3, actor, critic, model)
        return mabptt(state, s, noise, actor, model)

    update = jax.jit(jax.vmap(train_one, in_axes=(0, 0, None)))

    best = [(-1, -np.inf)] * len(seeds)
    history = []
    for i in range(steps + 1):
        if i:
            states, returns = update(states, keys, i)
            if i % (100 if cutoff is not None else 10) == 0 or i == 1:
                for log, score in zip(logs, np.asarray(returns), strict=True):
                    log.log(i, train_return=score)
        if i % interval and i not in (steps, steps - 10, steps - 2):
            continue
        stats = jax.device_get(validate(states[0], test_scenes))
        elapsed = time.perf_counter() - t
        for k, seed in enumerate(seeds):
            row = {name_: float(x[k]) for name_, x in stats.items()}
            if not np.isfinite(list(row.values())).all():
                raise ValueError("non-finite validation")
            metric = (row["success"], row["reward"])
            logs[k].log(i, **row, elapsed_s=elapsed)
            saved = metric > best[k] and (cutoff is None or elapsed + overhead <= cutoff)
            if saved:
                best[k] = metric
                nn.save(jax.tree.map(lambda x: x[k], states[0]), root / str(seed) / "best.npz")
            history.append(dict(**row, step=i, seed=seed, elapsed_s=elapsed, selected=saved))
        nn.report(root / "history.json", history)
        if name == "mappo" and i == 520:
            # Save the running validation winners used for the separate time comparison.
            for seed in seeds:
                target = out / "mappo_520" / str(seed) / "best.npz"
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(root / str(seed) / "best.npz", target)
        print(
            name,
            i,
            round(elapsed, 2),
            "win",
            stats["success"],
            "reward",
            stats["reward"],
            flush=True,
        )
        if cutoff is not None and elapsed + overhead > cutoff:
            break
    for log in logs:
        log.close()
