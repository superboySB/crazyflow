"""100 Hz HideAndSeek episodes on 500 Hz Crazyflow first-principles dynamics."""

import jax
import jax.numpy as jnp

from . import actor, plant, policy, task


def rollout(net, tables, theta, scene, vector=False, record=False):
    pos, q, cyl = scene[:3]
    data = plant.initialize(tables, pos, jnp.zeros_like(pos), *scene[3:])
    role = policy.roles(pos)
    oc = task.blocked(pos, q, cyl)
    # Only use the direction opposite the team centroid before first sighting.
    xy = -0.72 * policy.unit(pos.mean(1, keepdims=True)[..., :2])
    memory = jnp.concatenate([xy, jnp.ones_like(q[..., 2:3]) * 0.60], -1)
    init = (data, q, oc, memory, jnp.zeros_like(pos))

    def control(carry, _):
        data, q, oc, memory, prev = carry
        memory = jnp.where(oc.all(1)[:, None, None], memory, q)
        ref = policy.guidance(theta, role, data.states.pos, data.states.vel, memory, cyl)
        cmd, x = actor.command(net, data.states, ref, prev, tables[0])

        def tick(carry, _):
            data, q, oc, memory = carry
            force = task.evader_force(data.states.pos, q, cyl, oc)
            q = q + task.DT * task.evader_velocity(force, vector)
            data = plant.advance(data, cmd, tables[0])
            oc = task.blocked(data.states.pos, q, cyl)
            memory = jnp.where(oc.all(1)[:, None, None], memory, q)
            scores = task.score(data.states.pos, data.states.vel, q, cyl, oc)
            values = (
                (scores, data.states.pos, data.states.quat, data.states.vel, q, oc, ref, cmd)
                if record
                else scores
            )
            return (data, q, oc, memory), values

        (data, q, oc, memory), values = jax.lax.scan(tick, (data, q, oc, memory), None, length=2)
        return (data, q, oc, memory, x), values

    _, out = jax.lax.scan(control, init, None, length=task.STEPS // 2)
    return jax.tree.map(lambda x: x.reshape((task.STEPS, *x.shape[2:])), out)


def summary(scores):
    bad = (scores.wall + scores.pair + scores.cylinder > 0) | scores.ground
    first = jnp.where(scores.capture.any(0), jnp.argmax(scores.capture, 0) + 1, task.STEPS)
    unsafe_first = jnp.any(bad & ((jnp.arange(task.STEPS) + 1)[:, None] <= first), axis=0)
    hit = scores.capture.any(0)
    return dict(
        success=hit,
        safe=hit & ~bad.any(0),
        safe_first=hit & ~unsafe_first,
        first=first,
        capture=scores.capture.mean(0),
        visible=scores.visible.mean(0),
        cylinder=(scores.cylinder > 0).any(0),
        agents=(scores.pair > 0).any(0),
        wall=(scores.wall > 0).any(0),
        ground=scores.ground.any(0),
        nearest=scores.nearest.min(0),
        collision=bad.mean(0),
        reward=scores.reward.mean(0),
    )
