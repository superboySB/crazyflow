"""Single source of Crazyflow transitions for collection, MAPPO and evaluation."""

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

        def tracking(carry, _):
            data, prev, evader = carry
            cmd, x = actor.command(low, data.states, ref, prev, tables[0])

            def tick(carry, _):
                data, evader = carry
                q = c.move_target(data.states.pos, evader, cyl)
                data = plant.advance(data, cmd, tables[0])
                s = data.states
                evader = c.observe_target(s.pos, q, evader[2], cyl)
                output = None
                if mode in ("test", "video"):
                    scores = task.score(s.pos, s.vel, q, cyl, evader[1])
                    output = (
                        scores if mode == "test" else (scores, s.pos, s.quat, s.vel, q, evader[1])
                    )
                return (data, evader), output

            (data, evader), output = jax.lax.scan(tick, (data, evader), None, length=2)
            return (data, x, evader), output

        carry, ticks = jax.lax.scan(tracking, carry, None, length=c.K)
        data, prev, evader = carry
        reward = c.team_reward(data.states.pos, evader, cyl, u)
        if mode == "world":
            values = (before, ref, state(data, prev), data.states.pos - old_pos)
        elif mode == "ppo":
            # Centralized training only. Actor never reads the unmasked target or clock.
            central = jnp.concatenate(
                (
                    obs.reshape(obs.shape[0], -1),
                    old_target[:, 0],
                    jnp.full((obs.shape[0], 1), t / c.H),
                ),
                1,
            )
            values = (obs, central, u, mean, reward)
        else:
            values = (reward, ticks)
        return carry, values

    _, out = jax.lax.scan(high, init, (noise, jnp.arange(c.H)))
    if mode in ("test", "video"):
        rewards, ticks = out
        return rewards.mean(0), jax.tree.map(lambda x: x.reshape(task.STEPS, *x.shape[3:]), ticks)
    return out
