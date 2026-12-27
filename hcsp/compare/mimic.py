"""Online skill-model identification and short-horizon value-gradient BPTT.

The physical actor is the same one used for direct BPTT and MAPPO. Each update
refits a single-aircraft transition from new real data. A real lambda-return
critic bootstraps a 1- or 2-touch imagination window. Neither critic nor
transition weights are decision variables in the actor update.
"""

import jax
import jax.numpy as j
import optax

from .. import league, plant, policy, train
from . import agents, arena, world
from .runner import LOW, Log, actor_for, environment_key, make_validation

LAMBDA = 0.95
CRITIC_INPUT = arena.OBS + 42


def lambda_returns(rewards, valid, values):
    """Gamma one. Each valid touch earns a slice of the same final team score."""
    boot = j.concatenate([values[1:], j.zeros_like(values[:1])])
    continuation = j.concatenate([valid[1:], j.zeros_like(valid[:1])])

    def back(g, x):
        r, v, active, cont = x
        g = active * (r + cont * ((1 - LAMBDA) * v + LAMBDA * g))
        return g, g

    return jax.lax.stop_gradient(
        jax.lax.scan(
            back, j.zeros_like(values[0]), (rewards, boot, valid, continuation), reverse=True
        )[1]
    )


def value(critic, state, stage):
    return policy.mlp(critic, arena.central(state, stage))[..., 0]


def windows(p, model, critic, actor, seg, ctx, eps, cut, *, detach_value=False):
    """Split the three decisions once. Restart from a real state after the cut.

    Every action appears exactly once. The first window differentiates the
    critic w.r.t. the predicted boundary state. The second ends the possession.
    """
    initial = jax.tree.map(lambda x: x[0], seg.source)

    def step(carry, inputs):
        state, alive = carry
        i, noise, actual = inputs
        # Real states and valid flags are detached by the caller.
        state = jax.tree.map(lambda x, y: j.where(i == cut, y, x), state, actual.source)
        alive = j.where(i == cut, actual.valid.astype(j.float32), alive)
        stage = actual.stage
        raw = policy.mlp(actor, arena.observe(state, stage)) + noise
        successor, logit = world.forward(p, model, state, stage, raw, ctx)
        live = alive * jax.nn.sigmoid(logit)
        score = live * arena.reward(successor, stage) / 4.5
        tail = j.where(i + 1 == cut, live * value(critic, successor, j.minimum(stage + 1, 2)), 0.0)
        if detach_value:
            tail = jax.lax.stop_gradient(tail)
        return (successor, live), (score, tail)

    return jax.lax.scan(step, (initial, seg.valid[0].astype(j.float32)), (j.arange(3), eps, seg))[1]


def make_step(args, p, low, opt, model_tx, value_tx, *, warm):
    batch = args.batch if warm else args.batch // 2
    repeats = args.model_updates * (4 if warm else 1)

    @jax.jit
    def update(weights, states, key, i):
        actor, model, critic = weights
        actor_opt, model_opt, critic_opt = states
        env, noise = jax.random.split(key)
        sigma = 1.3 if warm else agents.exploration(i, args.steps)
        eps = sigma * jax.random.normal(noise, (3, batch, 2))
        seg, ctx = jax.tree.map(jax.lax.stop_gradient, arena.simulate(p, low, actor, env, eps))

        # Supervise both an individual physical touch and the three-touch chain.
        def fit(carry, k):
            w, o = carry
            subset = world.split((seg, ctx), jax.random.randint(k, (batch,), 0, batch))

            def loss(m):
                one = world.model_loss(p, m, subset, teacher=True)
                chain = world.model_loss(p, m, subset, teacher=False)
                return one + 0.4 * chain

            error, grad = jax.value_and_grad(loss)(w)
            delta, o = model_tx.update(grad, o)
            return (optax.apply_updates(w, delta), o), error

        (model, model_opt), errors = jax.lax.scan(
            fit, (model, model_opt), jax.random.split(jax.random.fold_in(key, 544), repeats)
        )

        # No imagined label is used to train V.
        r = arena.score(seg) / 4.5

        def critic_values(v):
            return jax.vmap(value, in_axes=(None, 0, 0))(v, seg.source, seg.stage)

        target = lambda_returns(r, seg.valid, critic_values(critic))

        def fit_value(v):
            return j.sum(optax.huber_loss(critic_values(v), target) * seg.valid) / j.maximum(
                1, seg.valid.sum()
            )

        critic_error, g = jax.value_and_grad(fit_value)(critic)
        delta, critic_opt = value_tx.update(g, critic_opt)
        critic = optax.apply_updates(critic, delta)
        stats = dict(reward=r.sum(0).mean(), model_loss=errors.mean(), critic_loss=critic_error)
        if not warm:
            cut = 1 + i % 2

            def objective(a):
                score, tail = windows(
                    p, model, critic, a, seg, ctx, eps, cut, detach_value=args.command == "cut"
                )
                return -(score + tail).sum(0).mean(), (score.sum(0).mean(), tail.sum(0).mean())

            (_, (pred, bootstrap)), grad = jax.value_and_grad(objective, has_aux=True)(actor)
            delta, actor_opt = opt.update(grad, actor_opt)
            actor = optax.apply_updates(actor, delta)
            stats.update(grad=optax.global_norm(grad), imagined_reward=pred, terminal=bootstrap)
        return (actor, model, critic), (actor_opt, model_opt, critic_opt), stats

    return update


def mimic(args, seed):
    log = Log(args, seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    validate = make_validation(p, low, args.validate)
    actor = actor_for(seed)
    critic = agents.network(jax.random.key(seed + 200), (CRITIC_INPUT, 96, 96, 1), gain=0.3)
    model = agents.network(
        jax.random.key(seed + 400), (world.FEATURES, 128, 128, world.TARGETS), gain=0.5
    )
    steps = args.steps - args.collect
    model_steps = args.model_updates * (4 * args.collect + steps)
    optimizers = (
        agents.optimizer(args.ma_lr, steps),
        agents.optimizer(0.002, model_steps),
        agents.optimizer(0.002, args.steps),
    )
    weights = (actor, model, critic)
    states = tuple(tx.init(w) for tx, w in zip(optimizers, weights))
    warm, regular = [make_step(args, p, low, *optimizers, warm=flag) for flag in (True, False)]

    def validation(i):
        before = log.best
        log.validate(validate, weights[0], i)
        if log.best > before:
            train.save(log.path / "world.npz", weights[1])
            train.save(log.path / "critic.npz", weights[2])

    validation(0)
    for i in range(1, args.steps + 1):
        run = warm if i <= args.collect else regular
        weights, states, stats = run(weights, states, environment_key(seed, i), i)
        if i % 8 == 0 or i == 1 or i == args.collect + 1:
            log.scalar("train", stats, i)
        if i % args.interval == 0 or i == args.steps:
            validation(i)
    imagined = steps * args.batch // 2
    log.finish(
        simulated=args.collect * args.batch + imagined,
        imagined=imagined,
        updates=steps,
        model_steps=model_steps,
        critic_steps=args.steps,
        world_hash=league.fingerprint(log.path / "world.npz"),
        critic_hash=league.fingerprint(log.path / "critic.npz"),
        trace_lambda=LAMBDA,
    )
