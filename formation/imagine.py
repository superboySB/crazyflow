"""MA-BPTT on a frozen identified vehicle with a hard-forward, soft-backward action."""

import json

import jax
import jax.numpy as jnp
import optax

from crazyflow.control.transform import motor_force2rotor_vel

from . import episode, plant, policy, task, world
from .log import read


def straight_through(logits, noise, temperature):
    """Sample hard primitive IDs and differentiate the soft displacement mixture."""
    scores = logits + noise
    ids = jnp.argmax(scores, -1).astype(jnp.int32)
    choices = jnp.asarray(policy.ACTIONS)
    probs = jax.nn.softmax(scores / temperature)
    soft = probs @ choices
    return ids, choices[ids] + (soft - jax.lax.stop_gradient(soft))


def interpolate(s, e, r):
    """Cubic Hermite translation within the learned 200 ms macro-step."""
    dt = world.PERIOD
    ds = e.pos - s.pos
    a = ds * 3.0 - dt * (2 * s.vel + e.vel)
    b = dt * (s.vel + e.vel) - 2.0 * ds
    pos = s.pos + r * (dt * s.vel + r * (a + r * b))
    vel = s.vel + (r / dt) * (2 * a + r * 3 * b)
    return world.State(pos, vel, *(x + r * (y - x) for x, y in zip(s[2:], e[2:])))


def initial(scene, tables):
    """Use the physical reset once to seed the learned transition state."""
    z = jnp.zeros_like(scene.initial)
    data = plant.initialize(tables, scene.initial, z, scene.rpy, scene.variation, scene.wind)
    return (
        scene.initial,
        world.pack(data.states),
        task.idle(scene),
        jnp.zeros(z.shape[:2], jnp.int32),
        jnp.zeros(len(z), bool),
    )


def rollout(net, model, scene, initial_state, target, upper, noises, bp, sensor, aux):
    """Same reset, target selection, throws and reward as PPO; trained transition only."""
    xi = world.domain(scene)

    def decision(carry, item):
        pos, x, ball, previous, bad = carry
        i, noise = item
        state = world.unpack(pos, x)
        obs, _ = policy.observe(state, previous, ball, target, scene, i * task.PER_ACTION, sensor)
        logits = policy.logits(net, obs)
        ids, delta = straight_through(logits, noise, bp["temperature"])
        goal = policy.reference(pos, target, delta)
        p, y = world.transition(model, pos, x, goal, xi)
        after = world.unpack(p, y)
        action_change = task.vector_norm(delta - jnp.asarray(policy.ACTIONS)[previous])

        def tick(carry, j):
            obj, prior = carry
            before = interpolate(state, after, j / task.PER_ACTION)
            now = interpolate(state, after, (j + 1) / task.PER_ACTION)
            t = i * task.PER_ACTION + j
            obj = task.tick_ball(scene, obj, before.pos, before.vel, t)
            a, b, c, d = jnp.moveaxis(now.quat, -1, 0)
            heading = jnp.stack(
                [1 - 2 * (b * b + c * c), 2 * (a * b + d * c), 2 * (a * c - d * b)], -1
            )
            diff = jnp.where(j == 0, action_change, 0.0)
            throttle = now.rotor_vel / upper
            change = task.vector_norm((now.rotor_vel - before.rotor_vel) / upper)
            m = task.measure(
                scene,
                obj,
                now.pos,
                now.vel,
                heading,
                now.ang_vel[..., 2],
                throttle.sum(-1),
                change,
                diff,
                target,
                t + 1,
                prior,
                False,
            )
            value = episode.training_signal(
                m.terms @ jnp.asarray(task.WEIGHTS), m.near, m.slot_error, diff, aux
            )
            return (obj, prior | m.unsafe.any(-1)), jnp.where(prior, 0.0, value.mean(-1))

        (ball, prior), result = jax.lax.scan(
            jax.checkpoint(tick), (ball, bad), jnp.arange(task.PER_ACTION)
        )
        return (p, y, ball, ids, prior), (result.mean(0), ~bad)

    width = bp["truncation"]

    def window(carry, item):
        carry = jax.tree.map(jax.lax.stop_gradient, carry)
        return jax.lax.scan(jax.checkpoint(decision), carry, item)

    steps = jnp.arange(task.H).reshape(-1, width)
    noise = noises.reshape(-1, width, *noises.shape[1:])
    last, (reward, valid) = jax.lax.scan(jax.checkpoint(window), initial_state, (steps, noise))
    return reward, valid, last[-1]


def create(cfg, tables, model):
    """Build an optimizer that never advances the physical plant during training."""
    bp = cfg["bptt"]
    shape = cfg["shape"]
    if task.H % bp["truncation"]:
        raise ValueError("Use a whole number of truncation windows")
    target = task.slots(shape)
    physical = tables[0]
    upper = motor_force2rotor_vel(
        jnp.asarray(physical["thrust_max"]), jnp.asarray(physical["rpm2thrust"])
    )
    schedule = optax.cosine_decay_schedule(bp["lr"], cfg["updates"], alpha=0.15)
    opt = optax.chain(optax.clip_by_global_norm(0.55), optax.adam(schedule, eps=1e-5))

    def init(seed):
        actor, _ = policy.networks(seed)
        return actor, opt.init(actor)

    @jax.jit
    def update(params, key, columns, balls, strength):
        actor, st = params
        a, x, _ = jax.random.split(key, 3)
        scene = task.scenes(a, cfg["batch"], shape, columns, balls, strength)
        start = initial(scene, tables)

        def perturb(t):
            return jax.random.gumbel(
                jax.random.fold_in(x, t), (cfg["batch"], len(target), policy.K)
            )

        noise = jax.vmap(perturb)(jnp.arange(task.H))

        def objective(actor):
            rew, valid, bad = rollout(
                actor, model, scene, start, target, upper, noise, bp, cfg["sensor"], cfg["aux"]
            )
            return -rew.sum() / jnp.maximum(1, valid.sum()), dict(
                clean=(~bad).mean(), valid=valid.mean()
            )

        (value, stats), grad = jax.value_and_grad(objective, has_aux=True)(actor)
        change, st = opt.update(grad, st)
        stats.update(reward=-value, gradient=optax.tree.norm(grad))
        return (optax.apply_updates(actor, change), st), stats

    return init, update


def train(args, cfg, tables):
    """Verify model provenance and reuse physical validation for model selection."""
    from . import report, rl

    model, meta = read(args.world / "best.npz")
    if meta["tables"] != list(tables):
        raise ValueError("Model and vehicle calibration differ")
    prior = json.loads((args.world / "timing.json").read_text())
    prior["sha256"] = report.digest(args.world / "best.npz")
    init, update = create(cfg, tables, model)
    _, _, validate = rl.create(cfg, tables)
    rl.run(args.root, cfg, tables, args.seeds, init, update, validate, prior)
