"""Closed-loop rollout and contact tests, shared by evaluation and PPO."""

import jax
import jax.numpy as jnp

from . import physics as ph
from . import policy


def clearance(p, target, obs):
    """3 m ceiling, 20 m square, subject sphere r=.22 and 7.5 cm airframe."""
    wall = jnp.minimum(
        10.0 - jnp.max(jnp.abs(p[..., :2]), -1), jnp.minimum(p[..., 2], 3.0 - p[..., 2])
    )
    gap = jnp.minimum(wall, jnp.linalg.norm(target - p, axis=-1) - 0.22)
    if obs.shape[1]:
        dist = jnp.linalg.norm(p[..., None, :2] - obs[..., :2], axis=-1) - obs[..., 2]
        gap = jnp.minimum(gap, jnp.min(dist, -1))
    return gap - 0.075


def advance(x, action, domain, target, next_target, obs):
    y, ticks = ph.step(x, action, domain)
    progress = (jnp.arange(ph.TICKS) + 1)[:, None, None] / ph.TICKS
    subjects = target + progress * (next_target - target)
    gap = clearance(ticks[:, :, :3], subjects, obs).min(0)
    return y, gap


@jax.jit
def fly(params, scene, residual=None):
    initial = scene.initial
    prev = jnp.broadcast_to(ph.HOVER, (len(initial), 4))
    history = jnp.tile((scene.target[0] - initial[:, :3])[:, None, :], (1, 4, 1))

    def body(carry, inputs):
        x, u, h = carry
        ref, target, later = inputs
        cmd = policy.act(params, x, u, ref, h[:, 0], h[:, 1])
        if residual is not None:
            from .amp import inference

            cmd = inference(residual, x, u, h, scene.obstacles, cmd)
        y, gap = advance(x, cmd, scene.domain, target, later, scene.obstacles)
        h = jnp.concatenate([(later - y[:, :3])[:, None, :], h[:, :3]], 1)
        return (y, cmd, h), (y, cmd, gap)

    _, (states, actions, gaps) = jax.lax.scan(
        body, (initial, prev, history), (scene.ref[:-1], scene.target[:-1], scene.target[1:])
    )
    gap0 = clearance(initial[:, :3], scene.target[0], scene.obstacles)
    return (
        jnp.concatenate([initial[None], states]),
        jnp.concatenate([actions, actions[-1:]]),
        jnp.concatenate([gap0[None], gaps]),
    )
