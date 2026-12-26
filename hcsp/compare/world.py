"""Learn and freeze a single-agent option model, then differentiate the three touches.

The model sees one aircraft and its control/ball context at a time. No plant,
collision kernel, or simulator call is made inside imagine() or its gradients.
"""

import jax
import jax.numpy as j
import numpy as np
import optax

from .. import plant, policy, train
from . import agents, arena
from .runner import LOW, Log, actor_for, environment_key, make_validation, write

FEATURES = 24
TARGETS = 13


def collect(p, low, seed, rounds, batch):
    @jax.jit
    def gather(key):
        env, noise = jax.random.split(key)
        # Broad pre-tanh exploration samples the center and both edges.
        raw = 1.3 * jax.random.normal(noise, (3, batch, 2))
        return arena.simulate(p, low, None, env, raw)

    rows = [gather(environment_key(seed, k + 1)) for k in range(rounds)]
    seg, contexts = zip(*rows)
    contacts = jax.tree.map(lambda *xs: j.concatenate(xs, axis=1), *seg)
    ctx = jax.tree.map(lambda *xs: j.concatenate(xs), *contexts)
    return jax.block_until_ready((contacts, ctx))


def split(batch, index):
    segments, ctx = batch
    return (jax.tree.map(lambda a: a[:, index], segments), jax.tree.map(lambda a: a[index], ctx))


def forward(p, model, source, stage, raw, ctx):
    """One batched f across the six flying agents. The moving ball couples successive stages."""
    pose = source.drones
    contact, incoming, t = arena.predict_contact(source.ball, arena.HEIGHT[stage, None])
    dest = arena.aim(stage, raw)
    flight = arena.TIMES[stage, None]
    desired = (dest - contact) / flight - 0.5 * policy.G * flight
    goal = policy.impact(p, contact, incoming, dest, flight)
    active = stage[:, None, None] == j.arange(6)[None, :, None]
    reference = j.where(active, goal[:, None, :3], ctx.anchors)
    agent = arena.cat(
        pose[..., :3] - reference,
        pose[..., 3:6] / 2.0,
        (ctx.domain - j.array([1.0, 1.0, 0.0, 0.0, 0.0])) * j.array([25.0, 12.0, 5.0, 5.0, 5.0]),
    )
    target = arena.cat(incoming / 7.0, desired / 7.0, goal[:, 3:6], goal[:, 6:] / 3.0)
    cmd = j.where(active, target[:, None], 0.0)
    cond = j.broadcast_to(arena.cat(t - 1.0, (ctx.rest - 0.8) * 30)[:, None], (*pose.shape[:2], 2))
    features = arena.cat(agent, cmd, cond, active.astype(pose.dtype))
    # The same network weights predict an executing or holding skill on each agent.
    y = policy.mlp(model, features)
    pos = reference + 0.08 * y[..., :3]
    vel = y[..., 3:6] * 2.0
    out = arena.at(y, stage)
    # Output velocity must be learned. No direct path from desired to realized velocity.
    b = contact + 0.1 * out[:, 6:9]
    v = j.array([0.0, 0.0, 4.0]) + j.array([5.0, 4.0, 4.0]) * out[:, 9:12]
    return arena.Start(arena.cat(pos, vel), arena.cat(b, v)), out[:, 12]


def forecast(p, model, batch, *, teacher):
    data, ctx = batch

    def step(state, sample):
        source = sample.source if teacher else state
        nxt, logit = forward(p, model, source, sample.stage, sample.pre_tanh, ctx)
        return nxt, (nxt, logit)

    initial = jax.tree.map(lambda x: x[0], data.source)
    return jax.lax.scan(step, initial, data)[1]


def model_loss(p, model, batch, *, teacher):
    data, _ = batch
    nxt, logit = forecast(p, model, batch, teacher=teacher)
    delta = nxt.drones - data.next.drones
    # Normalize each quantity by its useful tolerance, not its world offset.
    x = j.mean((delta / j.array([0.10, 0.10, 0.10, 0.8, 0.8, 0.8])) ** 2, axis=(-2, -1))
    b = nxt.ball - data.next.ball
    impact = j.mean((b / j.array([0.15, 0.15, 0.10, 0.20, 0.20, 0.20])) ** 2, axis=-1)
    live = optax.sigmoid_binary_cross_entropy(logit, data.touched.astype(j.float32))
    return j.mean(data.touched * (x + impact) + 0.05 * data.valid * live)


def diagnostics(p, model, batch):
    data, _ = batch
    result = dict(attempts=data.valid.sum(), successful=data.touched.sum())
    for teacher in (True, False):
        pred, logit = forecast(p, model, batch, teacher=teacher)
        delta = pred.ball - data.next.ball
        xyz = pred.drones[..., :3] - data.next.drones[..., :3]
        velocity = pred.drones[..., 3:] - data.next.drones[..., 3:]
        n = j.maximum(data.touched.sum(), 1)
        label = "one" if teacher else "chain"

        def rmse(err):
            mse = j.mean(err.reshape((3, -1, err[0, 0].size)) ** 2, axis=-1)
            return j.sqrt(j.sum(data.touched * mse) / n)

        result.update(
            {
                f"{label}_drone_m": rmse(xyz),
                f"{label}_drone_mps": rmse(velocity),
                f"{label}_ball_m": rmse(delta[..., :3]),
                f"{label}_ball_mps": rmse(delta[..., 3:]),
                f"{label}_contact_brier": j.mean((jax.nn.sigmoid(logit) - data.touched) ** 2),
            }
        )
        pred_score = (
            jax.vmap(arena.reward)(pred, data.stage) * j.cumprod(jax.nn.sigmoid(logit), 0)
        ).sum(0) / 4.5
        result[label + "_team_mae"] = j.abs(pred_score - agents.team_return(data)).mean()
    return result


def fit(p, training, held_out, args, seed, log):
    model = agents.network(jax.random.key(seed + 400), (FEATURES, 128, 128, TARGETS), gain=0.5)
    opt = agents.optimizer(0.002, args.fit_steps)
    state = opt.init(model)

    @jax.jit
    def train_step(model, state, key):
        idx = jax.random.randint(key, (args.batch,), 0, training[0].stage.shape[1])
        sampled = split(training, idx)

        def loss(w):
            return model_loss(p, w, sampled, teacher=True) + 0.4 * model_loss(
                p, w, sampled, teacher=False
            )

        value, grad = jax.value_and_grad(loss)(model)
        updates, state = opt.update(grad, state)
        return optax.apply_updates(model, updates), state, value

    key = jax.random.key(seed + 500)
    for i in range(1, args.fit_steps + 1):
        model, state, loss = train_step(model, state, jax.random.fold_in(key, i))
        if i % 32 == 0 or i == args.fit_steps:
            log.scalar("model", {"objective": loss}, i)
    jax.block_until_ready(model)
    stats = jax.jit(diagnostics)(p, model, held_out)
    stats = {k: float(v) for k, v in stats.items()}
    log.scalar("model", stats, args.fit_steps)
    train.save(log.path / "world.npz", model)
    return model, stats


def rollout(p, model, actor, start, ctx, eps, *, detach=False):
    """Run autoregressive f, re-observe successors, and backpropagate the common team score."""

    def step(carry, sample):
        state, survival = carry
        i, noise = sample
        stage = j.full((len(noise),), i)
        obs = arena.observe(state, stage)
        raw = policy.mlp(actor, obs) + noise
        successor, logit = forward(p, model, state, stage, raw, ctx)
        live = survival * jax.nn.sigmoid(logit)
        # The expected score has survival probabilities instead of binary touches.
        seg = arena.Segment(state, successor, stage, raw, j.ones_like(live, dtype=bool), live)
        carry = (successor, live)
        if detach:
            carry = jax.tree.map(jax.lax.stop_gradient, carry)
        return carry, seg

    return jax.lax.scan(step, (start, j.ones((len(start.ball),))), (j.arange(3), eps))[1]


def imagine(p, model, actor, start, ctx, eps, *, detach=False):
    return arena.score(rollout(p, model, actor, start, ctx, eps, detach=detach))


def ma(args, seed):
    log = Log(args, seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    validate = make_validation(p, low, args.validate)
    actor = actor_for(seed)
    log.validate(validate, actor, 0)
    begin = log.elapsed()
    all_data = collect(p, low, seed, args.collect, args.batch)
    boundary = (args.collect - max(1, args.collect // 8)) * args.batch
    training = split(all_data, slice(None, boundary))
    held = split(all_data, slice(boundary, None))
    acquired = log.elapsed()
    model, stats = fit(p, training, held, args, seed, log)
    model = jax.tree.map(jax.lax.stop_gradient, model)
    stats.update(
        train_episodes=boundary,
        held_episodes=held[0].stage.shape[1],
        collect_seconds=acquired - begin,
        fit_seconds=log.elapsed() - acquired,
    )
    print("World", stats, flush=True)
    write(log.path / "model.json", stats)
    steps = args.steps - args.collect
    opt = agents.optimizer(args.ma_lr, steps)
    state = opt.init(actor)
    # Only real initial states from the training split are eligible for resampling.
    starts = jax.tree.map(lambda x: x[0], training[0].source)
    # A training-only cache lets MAPPO-WM draw the exact same starts and actions' noise.
    np.savez(log.path / "snapshots" / "pool.npz", *starts, *training[1])

    @jax.jit
    def update(actor, state, key, i, starts, contexts):
        pick, explore = jax.random.split(key)
        idx = jax.random.randint(pick, (args.batch,), 0, boundary)
        initial, ctx = jax.tree.map(lambda x: x[idx], (starts, contexts))
        eps = agents.exploration(i, steps) * jax.random.normal(explore, (3, args.batch, 2))

        def objective(a):
            return -imagine(p, model, a, initial, ctx, eps).sum(0).mean() / 4.5

        loss, grad = jax.value_and_grad(objective)(actor)
        delta, state = opt.update(grad, state)
        return (
            optax.apply_updates(actor, delta),
            state,
            dict(reward=-loss, grad=optax.global_norm(grad)),
        )

    for i in range(1, steps + 1):
        spent = i + args.collect
        actor, state, result = update(
            actor, state, environment_key(seed, spent), i, starts, training[1]
        )
        if i % 8 == 0 or i == 1:
            log.scalar("train", result, spent)
        if spent % args.interval == 0 or spent == args.steps:
            log.validate(validate, actor, spent)
    log.finish(simulated=args.collect * args.batch, imagined=steps * args.batch, updates=steps)


def mappo_wm(args, seed):
    """A score function control on exactly the same frozen world, starts and noise."""
    import json

    from .. import league

    source = args.output / "ma" / str(seed)
    shared = json.loads((source / "config.json").read_text())
    for key in ("batch", "collect", "fit_steps", "steps", "interval", "validate"):
        if shared[key] != getattr(args, key):
            raise ValueError(f"{key} differs from MA-BPTT")
    details = json.loads((source / "model.json").read_text())
    boundary = details["train_episodes"]
    cost = details["collect_seconds"] + details["fit_seconds"]
    with np.load(source / "snapshots" / "pool.npz") as f:
        pool = [j.asarray(f[f"arr_{i}"]) for i in range(5)]
    starts, contexts = arena.Start(*pool[:2]), arena.Context(*pool[2:])
    model = train.load(source / "world.npz")
    log = Log(args, seed)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    validate = make_validation(p, low, args.validate)
    steps = args.steps - args.collect
    make, update = agents.make_ppo(steps, args.ppo_lr, args.epochs)
    weights, state = make(actor_for(seed), jax.random.key(seed + 200))
    log.validate(validate, weights[0], 0)
    # Charge the shared collection and fitting even though no second fit was needed.
    log.start -= cost

    @jax.jit
    def step(weights, state, key, i, starts, contexts):
        pick, explore = jax.random.split(key)
        idx = jax.random.randint(pick, (args.batch,), 0, boundary)
        initial, ctx = jax.tree.map(lambda x: x[idx], (starts, contexts))
        sigma = agents.exploration(i, steps)
        eps = sigma * jax.random.normal(explore, (3, args.batch, 2))
        transitions = rollout(p, model, weights[0], initial, ctx, eps)
        return update(weights, state, jax.tree.map(jax.lax.stop_gradient, transitions), sigma)

    for i in range(1, steps + 1):
        spent = i + args.collect
        weights, state, stats = step(
            weights, state, environment_key(seed, spent), i, starts, contexts
        )
        if i % 8 == 0 or i == 1:
            log.scalar("train", stats, spent)
        if spent % args.interval == 0 or spent == args.steps:
            log.validate(validate, weights[0], spent)
    log.finish(
        simulated=args.collect * args.batch,
        imagined=steps * args.batch,
        updates=steps,
        world_hash=league.fingerprint(source / "world.npz"),
        shared_charge_seconds=cost,
    )
