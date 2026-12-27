"""Control experiment using the exact MA-BPTT transition, pool, policy and noise.

Only the reverse pass changes. The third touch starts from the second predicted
state with gradients stopped. A differentiable boundary value carries estimated
credit across the cut. Critic targets come exclusively from the imagined path.
"""

import jax
import jax.numpy as j
import numpy as np
import optax

from .. import league, plant, policy, train
from . import agents, arena, mimic, study, world
from .results import CASES, episode_log, load
from .runner import LOW, Log, actor_for, environment_key, make_validation, write


def returns(quality, probabilities, values):
    """Conditional remaining score before each attempt, gamma one, terminal zero."""
    next_v = j.concatenate((values[1:], j.zeros_like(values[:1])))

    def step(g, sample):
        r, p, v = sample
        g = p * (r + (1 - mimic.LAMBDA) * v + mimic.LAMBDA * g)
        return g, g

    target = jax.lax.scan(
        step, j.zeros_like(values[0]), (quality, probabilities, next_v), reverse=True
    )[1]
    return jax.lax.stop_gradient(target)


def dream(p, model, critic, actor, start, ctx, eps):
    """Reuse the three imagined decisions once, split into two plus one for BPTT."""

    def step(carry, sample):
        state, alive = carry
        i, noise = sample
        stage = j.full((len(noise),), i)
        raw = policy.mlp(actor, arena.observe(state, stage)) + noise
        successor, logit = world.forward(p, model, state, stage, raw, ctx)
        prob = jax.nn.sigmoid(logit)
        live = alive * prob
        reward = arena.reward(successor, stage) / 4.5
        boundary = i == 1
        tail = j.where(boundary, live * mimic.value(critic, successor, j.full_like(stage, 2)), 0.0)
        carry = jax.tree.map(
            lambda a: j.where(boundary, jax.lax.stop_gradient(a), a), (successor, live)
        )
        return carry, (state, stage, reward, prob, alive, live * reward, tail)

    return jax.lax.scan(step, (start, j.ones((len(start.ball),))), (j.arange(3), eps))[1]


def train_frozen(args, seed):
    source = args.output / "ma" / str(seed)
    original = load(source / "config.json")
    for key in ("steps", "collect", "batch", "ma_lr", "validate", "interval", "fit_steps"):
        if original[key] != getattr(args, key):
            raise ValueError(f"{key} differs from the corresponding MA-BPTT run")
    costs = load(source / "model.json")
    charge = costs["collect_seconds"] + costs["fit_seconds"]
    with np.load(source / "snapshots" / "pool.npz") as data:
        pool = [j.asarray(data[f"arr_{i}"]) for i in range(5)]
    starts, contexts = arena.Start(*pool[:2]), arena.Context(*pool[2:])
    model = train.load(source / "world.npz")
    log = Log(args, seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    validate = make_validation(p, low, args.validate)
    actor = actor_for(seed)
    critic = agents.network(jax.random.key(seed + 200), (mimic.CRITIC_INPUT, 96, 96, 1), gain=0.3)
    steps = args.steps - args.collect
    actor_tx = agents.optimizer(args.ma_lr, steps)
    value_tx = agents.optimizer(0.002, steps)
    weights = (actor, critic)
    states = (actor_tx.init(actor), value_tx.init(critic))

    @jax.jit
    def update(weights, states, key, i, starts, contexts):
        actor, critic = weights
        ao, vo = states
        pick, explore = jax.random.split(key)
        idx = jax.random.randint(pick, (args.batch,), 0, len(starts.ball))
        start, ctx = jax.tree.map(lambda x: x[idx], (starts, contexts))
        eps = agents.exploration(i, steps) * jax.random.normal(explore, (3, args.batch, 2))

        def objective(a):
            path = dream(p, model, critic, a, start, ctx, eps)
            return -(path[5] + path[6]).sum(0).mean(), path

        (_, path), ag = jax.value_and_grad(objective, has_aux=True)(actor)
        state, stage, r, prob, alive, score, tail = jax.tree.map(jax.lax.stop_gradient, path)

        def values(v):
            return jax.vmap(mimic.value, in_axes=(None, 0, 0))(v, state, stage)

        target = returns(r, prob, values(critic))

        def critic_loss(v):
            return j.sum(alive * optax.huber_loss(values(v), target)) / j.maximum(1.0, alive.sum())

        loss, vg = jax.value_and_grad(critic_loss)(critic)
        da, ao = actor_tx.update(ag, ao)
        dv, vo = value_tx.update(vg, vo)
        w = optax.apply_updates(weights, (da, dv))
        return (
            w,
            (ao, vo),
            dict(
                reward=score.sum(0).mean(),
                grad=optax.global_norm(ag),
                terminal=tail.sum(0).mean(),
                critic_loss=loss,
            ),
        )

    def validation(i):
        before = log.best
        log.validate(validate, weights[0], i)
        if log.best > before:
            train.save(log.path / "critic.npz", weights[1])

    validation(0)
    log.start -= charge
    for i in range(1, steps + 1):
        spent = i + args.collect
        weights, states, stats = update(
            weights, states, environment_key(seed, spent), i, starts, contexts
        )
        if i % 8 == 0 or i == 1:
            log.scalar("train", stats, spent)
        if spent % args.interval == 0 or spent == args.steps:
            validation(spent)
    log.finish(
        simulated=args.collect * args.batch,
        imagined=steps * args.batch,
        updates=steps,
        critic_steps=steps,
        trace_lambda=mimic.LAMBDA,
        shared_charge_seconds=charge,
        world_hash=league.fingerprint(source / "world.npz"),
        critic_hash=league.fingerprint(log.path / "critic.npz"),
    )


def evaluate(args):
    if args.source is None:
        raise ValueError("Use --source outputs or --source release/bptt")
    args.output.mkdir(parents=True, exist_ok=True)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    fn = study.episodes(p, train.load(LOW), args.episodes)
    rows, scores = [], []
    for seed in args.seed:
        path = study.folder(args.source, "frozen", seed)
        original = study.folder(args.source, "ma", seed)
        cfg = load(path / "config.json")
        if cfg["world_hash"] != league.fingerprint(original / "world.npz"):
            raise ValueError("Expected matching MA-BPTT transition")
        if cfg["actor_hash"] != league.fingerprint(path / "actor.npz") or cfg[
            "low_hash"
        ] != league.fingerprint(LOW):
            raise ValueError("Actor or low-level checkpoint mismatch")
        best = max(load(path / "history.json"), key=lambda row: row["reward"])
        if best != load(path / "selection.json"):
            raise ValueError("Checkpoint was not selected by validation score")
        actor = train.load(path / "actor.npz")
        for case, spec in CASES.items():
            metrics, *_ = fn(actor, jax.random.key(study.STUDY_KEY), *spec, 0)
            values = jax.device_get(metrics)
            scores.append(values)
            rows.append(
                dict(
                    seed=seed,
                    case=case,
                    step=best["step"],
                    seconds=cfg["seconds"],
                    **{k: float(v.mean()) for k, v in values.items()},
                )
            )
        print("Frozen", seed, "done", flush=True)
    write(args.output / "frozen.json", dict(holdout=study.STUDY_KEY, n=args.episodes, rows=rows))
    episode_log(args.output / "frozen.npz", scores)
