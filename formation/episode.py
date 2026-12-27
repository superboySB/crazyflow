"""Joint rollouts with real controller and rotor memory at every physics tick."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from crazyflow.control.transform import motor_force2rotor_vel

from . import control, plant, policy, task


class Summary(NamedTuple):
    """Running episode statistics, accumulated without storing whole trajectories."""

    failure: jax.Array
    first: jax.Array
    minimum: jax.Array
    raw: jax.Array
    normalized: jax.Array
    slots: jax.Array
    rpm: jax.Array
    commanded: jax.Array
    terms: jax.Array
    total: jax.Array
    lateral: jax.Array


class Transition(NamedTuple):
    """One joint policy decision with per-agent inputs and shared terminal flags."""

    obs: jax.Array
    features: jax.Array
    action: jax.Array
    logp: jax.Array
    valid: jax.Array
    done: jax.Array
    reward: jax.Array


def scores(s, final, throttle):
    """Apply the final mission checks and normalize full-episode accumulators."""
    clean = ~s.failure.any(-1)
    forward = (final[..., 1] > 40.0).all(-1)
    shape = s.raw < 5.0
    stable = throttle.mean(-1) < 0.005
    within = s.lateral < 2.5
    avg = s.slots / task.STEPS
    success = clean & forward & shape & stable
    return dict(
        success=success,
        clean=clean,
        forward=forward,
        formed=shape,
        stable=stable,
        close_formation=success & within & (avg < 0.20),
        column=s.failure[:, 0],
        ball=s.failure[:, 1],
        pair=s.failure[:, 2],
        crash=s.failure[:, 3],
        column_min=s.minimum[:, 0],
        ball_min=s.minimum[:, 1],
        pair_min=s.minimum[:, 2],
        first_s=s.first * task.DT,
        mean_y=final[..., 1].mean(-1),
        min_y=final[..., 1].min(-1),
        max_x=s.lateral,
        slot_error=avg,
        laplacian=s.normalized / task.STEPS,
        final_cost=s.raw,
        final_motor=throttle.mean(-1),
        motor_change=s.rpm / task.STEPS,
        action_change=s.commanded / task.STEPS,
        terms=s.terms / task.STEPS,
        reward=s.total / task.STEPS,
    )


def training_signal(value, near, slot_error, change, aux):
    """Rescale the four channels and optionally penalize close approaches."""
    value = value / 7.0
    if aux:
        close = jnp.clip((0.42 - near) / 0.27, 0.0, 1.0)
        value = value - 3.0 * close**2 - 0.36 * slot_error - 1.2 * change - 25 * (near < 0.15)
    return value


def rollout(
    net,
    tables,
    key,
    scene,
    shape,
    mode="evaluate",
    sensor="full",
    method="rl",
    aux=True,
    weights=task.WEIGHTS,
    lag_ticks=None,
):
    """Simulate all team decisions and return only the requested measurements."""
    n = len(scene.initial)
    target = task.slots(shape)
    n_agents = len(target)
    physical = tables[0]
    data = plant.initialize(
        tables, scene.initial, jnp.zeros_like(scene.initial), scene.rpy, scene.variation, scene.wind
    )
    upper = motor_force2rotor_vel(
        jnp.asarray(physical["thrust_max"]), jnp.asarray(physical["rpm2thrust"])
    )
    evaluation = mode != "train"
    prev = jnp.zeros((n, n_agents), jnp.int32)
    zeros = jnp.zeros(n)
    s = Summary(
        jnp.zeros((n, 4), bool),
        jnp.full(n, task.STEPS),
        jnp.full((n, 3), 1e3),
        zeros,
        zeros,
        zeros,
        zeros,
        zeros,
        jnp.zeros((n, 4)),
        zeros,
        zeros,
    )
    initial = (data, prev, task.idle(scene), s, jnp.zeros_like(prev, dtype=float))

    def navigation(carry, i):
        data, previous, ball, summary, last_delta = carry
        t = i * task.PER_ACTION
        obs, central = policy.observe(data.states, previous, ball, target, scene, t, sensor)
        logits = policy.logits(net, obs)
        if not evaluation:
            action = jax.random.categorical(jax.random.fold_in(key, i), logits).astype(jnp.int32)
            logp = jnp.take_along_axis(jax.nn.log_softmax(logits), action[..., None], axis=-1)[
                ..., 0
            ]
        elif method == "straight":
            action = jnp.zeros_like(previous)
        elif method == "potential":
            # Analytic finite-control-set baseline; same observations, primitives and servo.
            w = jnp.asarray([0.6, 0.55, 1.0, 4.0, 1.4, 1.0, 4.0, 1.4])
            action = jnp.argmin(obs[..., : len(w)] @ w, axis=-1).astype(jnp.int32)
        else:
            action = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        goal = policy.command(data.states.pos, target, action)
        if lag_ticks is not None:
            # Stress test only. Delay the transmitted lateral / height choice,
            # while keeping local Y synchronization on the original time grid.
            hold = policy.command(data.states.pos, target, previous)
        if mode == "diagnose":
            from . import world

            start = (data.states.pos, world.pack(data.states), goal)
        delta = jnp.linalg.norm(
            jnp.asarray(policy.ACTIONS)[action] - jnp.asarray(policy.ACTIONS)[previous], axis=-1
        )
        valid = ~summary.failure.any(-1)

        def servo(carry, j):
            data, ball, s, _ = carry
            past = s.failure.any(-1)
            tick = t + j
            before = ball
            ball = task.tick_ball(scene, ball, data.states.pos, data.states.vel, tick)
            rpm = data.states.rotor_vel
            ref = goal if lag_ticks is None else jnp.where(j < lag_ticks, hold, goal)
            if mode == "resolution":
                from .resolution import extra_events

                initial_state = data.states
                data, cmd, locations = control.fly(data, ref, physical, trace=True)
                extra = extra_events(scene, before, initial_state, tick, locations)
            else:
                data, cmd = control.fly(data, ref, physical)
            now = data.states
            p, v = now.pos, now.vel
            x, y, z, w = jnp.moveaxis(now.quat, -1, 0)
            heading = jnp.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1
            )
            throttle = now.rotor_vel / upper
            change = jnp.linalg.norm((now.rotor_vel - rpm) / upper, axis=-1)
            diff = jnp.where(j == 0, delta, 0.0)
            m = task.measure(
                scene,
                ball,
                p,
                v,
                heading,
                now.ang_vel[..., 2],
                throttle.sum(-1),
                change,
                diff,
                target,
                tick + 1,
                past,
                evaluation,
            )
            first = (~past) & m.unsafe.any(-1)
            value = m.terms @ jnp.asarray(weights)
            if not evaluation:
                # Scale the four-term reward. Additional potential is measured on actual positions.
                value = training_signal(value, m.near, m.slot_error, diff, aux)
                value = jnp.where(past[:, None], 0.0, value)
            s = Summary(
                s.failure | m.unsafe,
                jnp.where(first, tick + 1, s.first),
                jnp.minimum(s.minimum, m.distances),
                m.raw,
                s.normalized + m.normalized,
                s.slots + m.slot_error.mean(-1),
                s.rpm + change.mean(-1),
                s.commanded + diff.mean(-1),
                s.terms + m.terms.mean(1),
                s.total + value.mean(-1),
                jnp.maximum(s.lateral, jnp.abs(p[..., 0]).max(-1)),
            )
            if mode == "resolution":
                output = extra | m.unsafe
            elif mode == "video":
                output = dict(
                    pos=p,
                    vel=v,
                    quat=now.quat,
                    ball=ball.pos,
                    air=ball.launched & (ball.pos[..., 2] > 0.2),
                    gaps=m.distances,
                    flags=s.failure,
                    slot=m.slot_error,
                    action=action,
                    rpm=change,
                    cost=m.raw,
                    command=cmd,
                )
            else:
                output = value
            return (data, ball, s, change), output

        (data, ball, summary, last_delta), output = jax.lax.scan(
            servo, (data, ball, summary, last_delta), jnp.arange(task.PER_ACTION)
        )
        if not evaluation:
            done = summary.failure.any(-1) | (i == task.H - 1)
            avg = output.mean(0)
            # Per-agent and shared reward both see terminal incidents.
            reward = 0.75 * avg + 0.25 * avg.mean(1, keepdims=True)
            output = Transition(obs, central, action, logp, valid, done, reward)
        elif mode == "diagnose":
            output = (*start, data.states.pos, world.pack(data.states))
        elif mode == "resolution":
            output = output.any(0)
        elif mode != "video":
            output = None
        return (data, action, ball, summary, last_delta), output

    (end, _, _, summary, change), out = jax.lax.scan(navigation, initial, jnp.arange(task.H))
    metrics = scores(summary, end.states.pos, change)
    if mode == "video":
        out = jax.tree.map(lambda a: a.reshape(task.STEPS, *a.shape[2:]), out)
    return metrics, out
