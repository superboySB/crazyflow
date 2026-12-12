"""Vectorized closed loop shared by sampling, BPTT, evaluation and the GUI."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import physics as ph
from . import policy as net
from . import reference, task, vision


class Trace(NamedTuple):
    state: jax.Array
    following: jax.Array
    prev: jax.Array
    action: jax.Array
    raw: jax.Array
    obs: jax.Array
    cost: jax.Array
    ticks: jax.Array
    rgb: jax.Array


def rollout(params, scene, kind="state", *, noise=None, record=False, blind=False, augment=False):
    size = scene.initial.shape[0]
    prev = jnp.broadcast_to(ph.NEUTRAL, (size, 4))
    history = jnp.zeros((size, 9 if kind == "observer" else net.RGB_DIM))

    def body(carry, i):
        x, last, memory = carry
        image = jnp.zeros(())
        if kind == "rgb" or record:
            image = vision.render(
                x[:, :3],
                ph.rotation(x),
                scene.roll,
                scene.half,
                scene.sensor_keys[i],
                augment=augment,
            )
            if blind:
                image = jnp.zeros_like(image)
        if kind == "observer":
            base, memory = reference.observer_action(
                x, memory, scene.ref[i], scene.ff[i], scene.roll
            )
            obs = memory
        elif kind == "rgb":
            memory = net.visual_observation(image, ph.angles(x), last, memory)
            obs, base = memory, ph.NEUTRAL
        else:
            obs, base = net.observation(x, last, scene.ref[i], scene.ff[i], scene.roll, i)
        raw = jnp.zeros_like(base) if kind in ("observer", "pd") else net.mlp(params, obs)
        if noise is not None:
            raw += noise[i]
        action = net.command(base, raw)
        y, ticks = ph.step(x, last, action, scene.disturbances[i])
        cost = task.cost(y, scene.ref[i + 1], scene.roll, action, last, i)
        out = Trace(x, y, last, action, raw, obs, cost, ticks, image if record else jnp.zeros(()))
        return (y, action, memory), out

    return jax.lax.scan(body, (scene.initial, prev, history), jnp.arange(task.N))[1]
