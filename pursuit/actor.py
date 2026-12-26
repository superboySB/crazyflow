"""Velocity-conditioned attitude and collective policy shared by all three pursuers."""

import jax
import jax.numpy as jnp


def init_actor(key):
    layers = []
    for i, (ins, outs) in enumerate([(13, 48), (48, 48), (48, 3)]):
        scale = (1.0 if i < 2 else 0.04) / ins**0.5
        layers.append(
            (jax.random.normal(jax.random.fold_in(key, i), (ins, outs)) * scale, jnp.zeros((outs,)))
        )
    return layers


def command(weights, states, reference, previous, physical):
    """No installed wind, mass, rotor parameters or target truth are observed."""
    x = jnp.concatenate(
        [
            reference - states.vel,
            states.vel,
            2 * states.quat[..., :3],
            states.ang_vel / 3,
            previous[..., 2:3],
        ],
        -1,
    )
    for w, b in weights:
        x = jnp.tanh(x @ w + b)
    hover = physical["mass"] * -physical["gravity_vec"][2]
    thrust = jnp.clip(
        hover * (1 + 0.55 * x[..., 2:3]), 4 * physical["thrust_min"], 4 * physical["thrust_max"]
    )
    return jnp.concatenate((0.62 * x[..., :2], jnp.zeros_like(thrust), thrust), -1), x
