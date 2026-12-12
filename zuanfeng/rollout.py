"""Single-device differentiable RGB flight, vectorized over independent environments."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import physics as ph
from . import policy as net
from . import task, vision

type _FlightState = tuple[jax.Array, jax.Array, jax.Array]


class Trace(NamedTuple):
    """Time-major decision costs and all physics ticks for collision checks.

    The costs have shape (decisions, batch). The states have shape
    (decisions, ticks per decision, batch, 17).
    """

    cost: jax.Array
    ticks: jax.Array


def rollout(
    params: net.Params,
    scene: task.Scene,
    *,
    blind: bool = False,
    augment: bool = False,
    stable_grad: bool = False,
    remat: bool = False,
) -> Trace:
    """Run one closed-loop RGB flight per scene with fresh recurrent memory.

    The blind ablation zeroes the camera image. Augmentation perturbs the training
    sensor. Stable gradients detach close-range camera poses on the backward pass,
    and rematerialization recomputes image activations to save device memory.
    """
    batch = len(scene.initial)
    prev = jnp.broadcast_to(ph.NEUTRAL, (batch, 4))
    history = net.empty_history(params, batch)

    def sense(
        x: jax.Array, last: jax.Array, memory: jax.Array, i: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        camera = x
        if stable_grad:
            # Keep the forward pixels unchanged. Near the plane, features exit
            # the frustum and the camera derivative can become singular.
            camera = jnp.where(x[:, 0:1] < -0.27, x, jax.lax.stop_gradient(x))
        image = vision.render(
            camera[:, :3],
            ph.rotation(camera),
            scene.roll,
            scene.half,
            scene.sensor_keys[i],
            augment=augment,
        )
        if blind:
            image = jnp.zeros_like(image)
        return net.visual_step(params, vision.features(image), ph.angles(x), last, memory)

    # Recompute the RGB intermediate activations only on the backward pass.
    # This avoids retaining 32 full batches of per-pixel bar gradients.
    act = jax.checkpoint(sense, prevent_cse=False) if remat else sense

    def body(carry: _FlightState, i: jax.Array) -> tuple[_FlightState, Trace]:
        x, last, memory = carry
        action, memory = act(x, last, memory, i)
        y, ticks = ph.step(x, last, action, scene.disturbances[i], rate=net.is_rate(params))
        cost = task.cost(y, scene.ref[i + 1], scene.roll, action, last, i)
        return (y, action, memory), Trace(cost, ticks)

    return jax.lax.scan(body, (scene.initial, prev, history), jnp.arange(task.N))[1]
