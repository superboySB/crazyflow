"""Piecewise BPTT through the full six-vehicle Crazyflow simulation."""

import jax
import optax

from .. import plant, train
from . import agents, arena
from .runner import LOW, Log, actor_for, environment_key, make_validation


def physical(args, seed):
    log = Log(args, seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    validate = make_validation(p, low, args.validate)
    actor = actor_for(seed)
    tx = agents.optimizer(args.ma_lr, args.steps)
    state = tx.init(actor)

    @jax.jit
    def step(actor, state, key, i):
        env, noise = jax.random.split(key)
        eps = agents.exploration(i, args.steps) * jax.random.normal(noise, (3, args.batch, 2))

        def objective(params):
            # No surrogate contact or optimizer gradients. Only the actual forward
            # branch (hitter, hit interval, event masks) receives a derivative.
            seg, _ = arena.simulate(p, low, params, env, eps, remat=True)
            return -agents.team_return(seg).mean()

        loss, grad = jax.value_and_grad(objective)(actor)
        delta, state = tx.update(grad, state)
        return (
            optax.apply_updates(actor, delta),
            state,
            dict(reward=-loss, grad=optax.global_norm(grad)),
        )

    log.validate(validate, actor, 0)
    for i in range(1, args.steps + 1):
        actor, state, stats = step(actor, state, environment_key(seed, i), i)
        if i % 8 == 0 or i == 1:
            log.scalar("train", stats, i)
        if i % args.interval == 0 or i == args.steps:
            log.validate(validate, actor, i)
    log.finish(
        simulated=args.steps * args.batch,
        imagined=0,
        updates=args.steps,
        control_frames=arena.HORIZON,
        gradient="piecewise reverse mode with rematerialization",
    )
