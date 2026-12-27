"""Single source of Crazyflow transitions for collection, MAPPO and evaluation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from pursuit import actor, plant, task

from . import common as c


def state(data, prev):
    s = data.states
    # Translation invariant. The state starts with velocity, and includes propeller
    # speeds and the throttle memory consumed by the frozen tracking MLP.
    return jnp.concatenate(
        (s.vel, 2 * s.quat[..., :3], s.ang_vel / 4, (s.rotor_vel - 15800) / 5000, prev[..., 2:3]),
        -1,
    )


def domain(scene):
    return jnp.concatenate(((scene.variation - 1) * 10, scene.wind * 3), -1)


class Snapshot(NamedTuple):
    states: object
    attitude: object
    force_torque: object
    rotor_vel: jax.Array
    steps: jax.Array
    previous: jax.Array
    evader: tuple


def snapshot(carry):
    """All per-environment fields needed for an exact restart, excluding static tables."""
    data, prev, evader = carry
    controls = data.controls
    return Snapshot(
        data.states,
        controls.attitude.replace(params={}),
        controls.force_torque.replace(params={}),
        controls.rotor_vel,
        data.core.steps,
        prev,
        evader,
    )


def restart(tables, scene, initial):
    data = plant.initialize(tables, scene.agents, jnp.zeros_like(scene.agents), *scene[3:])
    controls = data.controls.replace(
        attitude=initial.attitude.replace(params=data.controls.attitude.params),
        force_torque=initial.force_torque.replace(params=data.controls.force_torque.params),
        rotor_vel=initial.rotor_vel,
    )
    data = data.replace(
        states=initial.states, controls=controls, core=data.core.replace(steps=initial.steps)
    )
    return data, initial.previous, initial.evader


def central(obs, target, time):
    """MAPPO and both online BPTT variants use the same critic inputs."""
    return jnp.concatenate(
        (
            obs.reshape(obs.shape[0], -1),
            target[:, 0],
            jnp.broadcast_to(time / c.H, (obs.shape[0],))[:, None],
        ),
        1,
    )


def advance(low, tables, carry, ref, cyl, mode):
    """One 10 Hz guidance period with five 50 Hz inner loops and 50 physics steps."""

    def tracking(carry, _):
        data, prev, evader = carry
        cmd, x = actor.command(low, data.states, ref, prev, tables[0])

        def tick(carry, _):
            data, evader = carry
            if mode == "direct":
                from .imagine import speed

                q, oc, _ = evader
                q = q + task.DT * speed(task.evader_force(data.states.pos, q, cyl, oc))
            else:
                q = c.move_target(data.states.pos, evader, cyl)
            data = plant.advance(data, cmd, tables[0])
            s = data.states
            evader = c.observe_target(s.pos, q, evader[2], cyl)
            output = None
            if mode in ("test", "video"):
                scores = task.score(s.pos, s.vel, q, cyl, evader[1])
                output = scores if mode == "test" else (scores, s.pos, s.quat, s.vel, q, evader[1])
            return (data, evader), output

        (data, evader), output = jax.lax.scan(tick, (data, evader), None, length=2)
        return (data, x, evader), output

    return jax.lax.scan(tracking, carry, None, length=c.K)


class Samples(NamedTuple):
    start: Snapshot
    model_data: tuple
    features: jax.Array
    reward: jax.Array


def episode(low, tables, net, scene, noise, mode):
    pos = scene.agents
    cyl = scene.cylinders
    data = plant.initialize(tables, pos, jnp.zeros_like(pos), *scene[3:])
    evader = c.reset(scene)
    role = c.policy.roles(pos)
    init = (data, jnp.zeros_like(pos), evader)

    def high(carry, inputs):
        data, prev, evader = carry
        perturb, t = inputs
        obs, base = c.observation(role, data.states.pos, data.states.vel, evader, cyl)
        mean = c.apply(net, obs)
        u = mean + perturb
        ref = c.reference(base, u)
        before = state(data, prev)
        old_pos = data.states.pos
        old_target = evader[0]
        initial = snapshot(carry) if mode == "online" else None
        carry, ticks = advance(low, tables, carry, ref, cyl, mode)
        data, prev, evader = carry
        reward = c.team_reward(data.states.pos, evader, cyl, u)
        if mode in ("world", "online"):
            values = (before, ref, state(data, prev), data.states.pos - old_pos)
            if mode == "online":
                values = Samples(initial, values, central(obs, old_target, t), reward)
        elif mode == "ppo":
            values = (obs, central(obs, old_target, t), u, mean, reward)
        else:
            values = (reward, ticks)
        return carry, values

    _, out = jax.lax.scan(high, init, (noise, jnp.arange(c.H)))
    if mode in ("test", "video"):
        rewards, ticks = out
        return rewards.mean(0), jax.tree.map(lambda x: x.reshape(task.STEPS, *x.shape[3:]), ticks)
    return out
