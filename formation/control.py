"""Three dimensional tracking servo for the local command selected by the actor."""

import jax.numpy as jnp

from . import plant


def fly(data, goal, physical, trace=False):
    """Goal is (lateral lane, forward speed, altitude); parameters remain nominal."""
    state = data.states
    pos, vel = state.pos, state.vel
    mass = physical["mass"]
    qx, qy, qz, qw = jnp.moveaxis(state.quat, -1, 0)
    wx, wy, _ = jnp.moveaxis(state.ang_vel, -1, 0)
    tx = 19.62 * (qw * qy + qx * qz)
    ty = 19.62 * (qy * qz - qw * qx)
    x = jnp.clip(
        23 * (goal[..., 0] - pos[..., 0]) - 9.2 * vel[..., 0] - 0.78 * tx - 0.48 * wy, -5, 5
    )
    y = jnp.clip(
        6.8 * (goal[..., 1] - vel[..., 1]) + 0.885 * vel[..., 1] - 0.77 * ty + 0.48 * wx, -5, 5
    )
    z = (
        jnp.clip(15 * (goal[..., 2] - pos[..., 2]) - 5.7 * vel[..., 2], -3.5, 3.5)
        - physical["gravity_vec"][2]
    )
    roll = -jnp.arctan2(y, jnp.sqrt(x * x + z * z))
    pitch = jnp.arctan2(x, z)
    thrust = mass * jnp.sqrt(x * x + y * y + z * z)
    cmd = jnp.stack([roll, pitch, jnp.zeros_like(x), thrust], -1)
    if trace:
        state, points = plant.advance(data, cmd, physical, trace=True)
        return state, cmd, points
    return plant.advance(data, cmd, physical), cmd
