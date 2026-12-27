"""Long, paired runs. Only the policy and its physical validation enter selection."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax

from . import model, plant, task, train
from . import network as nn

METHODS = ("mappo", "physical", "supermimic", "mabptt")
CONTROLS = ("sm_frozen", "truncated")
PHASED = ("phase_value", "phase_cut")
FROZEN = ("mabptt", *CONTROLS)
EXTENDED = tuple("long_" + name for name in FROZEN)
LONG_PHASED = tuple("long_" + name for name in PHASED)
LONG_STEPS = 32000
LABELS = ("MAPPO", "Physical BPTT", "SuperMimic", "MA-BPTT")
SEEDS = (13147, 20857, 31627, 43313, 57803)
VALID_KEY = 897165
STEPS = 1200
BATCH = 128
WINDOW = 10
WARMUP = 32
FIT_UPDATES = 8


def inputs(key, index, batch, steps):
    """Step-indexed keys pair data and per-drone exploration across all methods."""
    a, b, c = jax.random.split(jax.random.fold_in(key, index), 3)
    s = task.scene(a, batch)
    std = 0.37 - 0.29 * (index - 1) / steps
    noise = jax.random.normal(b, (model.H, *s.start.shape)) * std
    return s, noise, std, c


def physical_rewards(pi, s, noise, remat):
    """Reverse-mode through all 4,500 Crazyflow ticks. No learned transition."""
    integrate = jax.checkpoint(plant.step, prevent_cse=False) if remat else plant.step

    def step(carry, e):
        d, prev = carry
        x = plant.flight_state(d)
        z = nn.apply(pi, task.observe(x, prev, s)) + e
        u = task.action(z, x, prev, s)
        dn = integrate(d, u)
        r = task.reward(x[..., :2], dn.states.pos[..., :2], u, prev, s)
        return (dn, u), r

    initial = (plant.initial(s.start, s.wind), j.zeros_like(s.start))
    return jax.lax.scan(step, initial, noise)[1]


def pathwise(state, calculate, optimizer):
    def objective(net):
        reward = calculate(net)
        discount = task.GAMMA ** j.arange(model.H)[:, None]
        return -j.mean(reward * discount), reward.sum(0).mean()

    net, opt_state = state
    (_, score), g = jax.value_and_grad(objective, has_aux=True)(net)
    diff, opt_state = optimizer.update(g, opt_state, net)
    return (optax.apply_updates(net, diff), opt_state), {
        "train_return": score,
        "actor_grad_norm": optax.tree.norm(g),
    }


def validation(seeds, n):
    common = task.scene(jax.random.key(VALID_KEY), n)
    return jax.tree.map(lambda x: j.broadcast_to(x, (len(seeds), *x.shape)), common)


def schedule(steps):
    if steps == LONG_STEPS:
        return [0, 50, 100, 200, 500, 800, 1200, *range(2000, steps + 1, 1000)]
    if steps < 50:
        return list(range(steps + 1))
    return sorted({0, 10, 25, steps - 10, steps, *range(50, steps, 50)})


def init_experiment(name, keys, batch, steps, remat, models):
    """Use the same initial actor even when training includes a value network."""
    is_ppo = name == "mappo"
    lr = 0.00035 if is_ppo else 0.002
    online = name == "supermimic"
    warmup = min(WARMUP, steps // 4) if online else 0
    count = steps * train.EPOCHS * train.MINIBATCHES if is_ppo else steps - warmup
    actor = train.optimizer(lr, count)
    critic = train.optimizer(0.001, count)
    if online:
        from . import mimic

        init, advance = mimic.experiment(actor, warmup, WINDOW, FIT_UPDATES)
    elif name in CONTROLS + PHASED:
        from . import mimic

        init, advance = mimic.frozen_experiment(actor, WINDOW, name in ("sm_frozen", "phase_value"))
    else:

        def init(key):
            return train.init(key, name, actor, critic)

    def one(state, key, wm, i):
        scene, noise, sigma, extra = inputs(key, i, batch, steps)
        if is_ppo:
            state, score = train.mappo(state, scene, noise, sigma, extra, actor, critic, None)
            return state, dict(train_return=score)
        if name == "physical":
            return pathwise(state, lambda p: physical_rewards(p, scene, noise, remat), actor)
        if online:
            return advance(state, scene, noise, extra, i)
        if name in PHASED:
            phase = jax.random.randint(extra, (batch,), 0, WINDOW)
            return advance(state, scene, noise, wm, phase)
        if name in CONTROLS:
            return advance(state, scene, noise, wm)
        if name == "mabptt":
            return pathwise(state, lambda p: task.imagine(p, wm, scene, noise), actor)
        raise ValueError(name)

    f = jax.jit(jax.vmap(one, in_axes=(0, 0, 0 if models is not None else None, None)))
    return jax.vmap(init)(keys), f, lr, warmup


def method(out, name, steps=STEPS, batch=BATCH, valid=128, seeds=SEEDS, remat=False):
    folder = name
    root = out / folder
    name = name.removeprefix("long_")
    root.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    keys = jax.vmap(jax.random.key)(j.array(seeds))
    models = None
    cost = 0.0
    if name in FROZEN + PHASED:
        dirs = [out / "models" / str(seed) for seed in seeds]
        models = jax.tree.map(lambda *x: j.stack(x), *[nn.load(d / "best.npz") for d in dirs])
        cost = sum(json.loads((d / "metrics.json").read_text())["total_s"] for d in dirs)
    states, update, lr, warmup = init_experiment(name, keys, batch, steps, remat, models)
    scenes = validation(seeds, valid)
    checkpoints = schedule(steps)
    cfg = dict(
        method=folder,
        steps=steps,
        batch=batch,
        valid=valid,
        valid_key=VALID_KEY,
        seeds=seeds,
        lr=lr,
        warmup=warmup,
        remat=remat,
        model_s=cost,
        checkpoints=checkpoints,
        backend=jax.default_backend(),
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
    )
    if name == "supermimic":
        cfg.update(horizon=WINDOW, model_updates=FIT_UPDATES)
    if name in CONTROLS + PHASED:
        cfg.update(horizon=WINDOW, bootstrap=name in ("sm_frozen", "phase_value"))
    if name in PHASED:
        cfg["random_phase"] = True
    nn.report(root / "config.json", cfg)
    logs = [nn.Logger(root / str(seed)) for seed in seeds]
    best = [(-1, -np.inf)] * len(seeds)
    history = []
    log_every = 100 if steps == LONG_STEPS else 10
    for i in range(steps + 1):
        if i:
            states, info = update(states, keys, models, i)
            if i in checkpoints or i == 1 or i % log_every == 0:
                details = jax.device_get(info)
                if not all(np.isfinite(a).all() for a in details.values()):
                    raise ValueError((name, i, details))
                for k, log in enumerate(logs):
                    log.log(i, **{key: x[k] for key, x in details.items()})
                if i == 1 or (i % log_every == 0 and i not in checkpoints):
                    print(
                        name,
                        i,
                        round(time.perf_counter() - start, 2),
                        "train",
                        round(float(details["train_return"].mean()), 4),
                        flush=True,
                    )
        if i not in checkpoints:
            continue
        stats = jax.device_get(train.validate(states[0], scenes))
        elapsed = time.perf_counter() - start
        for k, seed in enumerate(seeds):
            row = {field: float(x[k]) for field, x in stats.items()}
            if not np.isfinite(list(row.values())).all():
                raise ValueError((name, i, seed, row))
            logs[k].log(i, **row, elapsed_s=elapsed, total_s=elapsed + cost)
            metric = (row["success"], row["reward"])
            saved = metric > best[k]
            if saved:
                best[k] = metric
                pi = jax.tree.map(lambda x: x[k], states[0])
                nn.save(pi, root / str(seed) / "best.npz")
                # Keep these only in scratch until the time thresholds are known.
                nn.save(pi, out / "_candidates" / folder / str(seed) / f"{i}.npz")
                if name in ("sm_frozen", "phase_value"):
                    nn.save(
                        jax.tree.map(lambda x: x[k], states[2]), root / str(seed) / "critic.npz"
                    )
                if name == "supermimic":
                    for sub, idx in [("model", 2), ("critic", 4)]:
                        nn.save(
                            jax.tree.map(lambda x: x[k], states[idx]),
                            root / str(seed) / f"{sub}.npz",
                        )
            history.append(dict(**row, seed=seed, step=i, elapsed_s=elapsed, selected=saved))
        nn.report(root / "history.json", history)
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
    for log in logs:
        log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method",
        choices=(
            *METHODS,
            *CONTROLS,
            *EXTENDED,
            *PHASED,
            *LONG_PHASED,
            "long_phases",
            "models",
            "all",
            "extended",
            "phases",
        ),
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/super"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--remat", action="store_true", help="recompute physics steps in backward for lower memory"
    )
    args = parser.parse_args()
    opts = dict(steps=4, batch=8, valid=8, seeds=(17, 23)) if args.smoke else {}
    runs = {
        "all": ("models", *METHODS, *CONTROLS),
        "extended": EXTENDED,
        "phases": PHASED,
        "long_phases": LONG_PHASED,
    }
    for name in runs.get(args.method, (args.method,)):
        if name == "models":
            for seed in opts.get("seeds", SEEDS):
                model.fit(
                    args.out / "models" / str(seed),
                    seed=seed + 100000,
                    **(dict(n=128, steps=20) if args.smoke else {}),
                )
        else:
            settings = (
                {"steps": LONG_STEPS} if name in EXTENDED + LONG_PHASED and not args.smoke else opts
            )
            method(args.out, name, remat=args.remat, **settings)


if __name__ == "__main__":
    main()
