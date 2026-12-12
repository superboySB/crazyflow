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


def rollout(
    params,
    scene,
    kind="state",
    *,
    noise=None,
    record=False,
    blind=False,
    augment=False,
    stable_grad=False,
    solid=0,
    pixel_jitter=0.16,
    detach_solid=False,
):
    size = scene.initial.shape[0]
    recurrent = kind == "rgb" and isinstance(params, dict)
    if recurrent and noise is not None:
        raise ValueError("PPO residual noise requires a feed-forward policy")
    prev = jnp.broadcast_to(ph.NEUTRAL, (size, 4))
    history = net.empty_history(params, size) if kind == "rgb" else jnp.zeros((size, 9))

    def body(carry, i):
        x, last, memory = carry
        image = jnp.zeros(())
        if kind == "rgb" or record:
            camera = x
            if stable_grad:
                # Clip only the backward path through near-field rasterization.
                # The LEDs leave the image here and d(pixel)/d(pose) can explode.
                camera = jnp.where(x[:, 0:1] < -0.27, x, jax.lax.stop_gradient(x))
            image = vision.render(
                camera[:, :3],
                ph.rotation(camera),
                scene.roll,
                scene.half,
                scene.sensor_keys[i],
                augment=augment,
                solid=solid,
                wall_half=task.WALL_HALF,
                pixel_jitter=pixel_jitter,
            )
            if solid and detach_solid:
                # Backprop through flight and memory, but not the surrogate
                # camera derivatives of the discontinuously rasterized images.
                image = jnp.concatenate((jax.lax.stop_gradient(image[:solid]), image[solid:]))
            if blind:
                image = jnp.zeros_like(image)
        if kind == "observer":
            base, memory = reference.observer_action(
                x, memory, scene.ref[i], scene.ff[i], scene.roll
            )
            obs = memory
        elif recurrent:
            action, memory = net.visual_step(params, image, ph.angles(x), last, memory)
            raw = jnp.zeros_like(action)
            obs = memory
        elif kind == "rgb":
            memory = net.visual_observation(image, ph.angles(x), last, memory)
            obs, base = memory, ph.NEUTRAL
        else:
            obs, base = net.observation(x, last, scene.ref[i], scene.ff[i], scene.roll, i)
        if not recurrent:
            raw = jnp.zeros_like(base) if kind in ("observer", "pd") else net.mlp(params, obs)
            if noise is not None:
                raw += noise[i]
            action = net.command(base, raw)
        y, ticks = ph.step(x, last, action, scene.disturbances[i])
        cost = task.cost(y, scene.ref[i + 1], scene.roll, action, last, i)
        out = Trace(x, y, last, action, raw, obs, cost, ticks, image if record else jnp.zeros(()))
        return (y, action, memory), out

    return jax.lax.scan(body, (scene.initial, prev, history), jnp.arange(task.N))[1]
