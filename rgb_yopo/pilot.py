"""Track world-frame quintic references with the Crazyflow cf21B_500 rotor model."""

import jax.numpy as jnp
from jax import Array

from crazyflow import physics as ph


def initialize(pos: Array, yaw: Array) -> Array:
    """Create [B,17] steady hover states, with yaw in radians and rotors in RPM."""
    zero = jnp.zeros_like(yaw)
    quat = jnp.stack((zero, zero, jnp.sin(0.5 * yaw), jnp.cos(0.5 * yaw)), axis=-1)
    hover = ph.rpm(-ph.P["gravity_vec"][2] * ph.MASS / 4)
    return jnp.concatenate(
        (pos, quat, jnp.zeros((len(pos), 6)), jnp.full((len(pos), 4), hover)), axis=-1
    )


def command(x: Array, ref: Array, yaw: Array) -> Array:
    """Convert [B,3,3] position, velocity, acceleration and [B] heading to CTBR."""
    rotation = ph.rotation(x)
    velocity = x[:, 7:10]
    drag_body = ((rotation.mT @ velocity[..., None])[..., 0] @ ph.P["drag_matrix"].T) / ph.MASS
    force = (
        ref[:, 2]
        + jnp.array([20.0, 20.0, 21.0]) * (ref[:, 0] - x[:, :3])
        + jnp.array([6.0, 6.0, 7.0]) * (ref[:, 1] - velocity)
        - ph.P["gravity_vec"]
        - (rotation @ drag_body[..., None])[..., 0]
    )
    # Reserve positive vertical thrust and limit the requested tilt to 45 degrees.
    up = jnp.maximum(force[:, 2], 2.8)
    lateral = jnp.sqrt(jnp.maximum((force[:, :2] ** 2).sum(-1), 1e-8))
    scale = jnp.minimum(up / lateral, 1.0)
    target = jnp.stack((force[:, 0] * scale, force[:, 1] * scale, up), axis=-1)
    thrust = jnp.linalg.norm(target, axis=-1)
    z_body = (rotation.mT @ (target / thrust[:, None])[..., None])[..., 0]
    # Roll and pitch follow e_z cross desired z, expressed in body axes.
    p, q = -14.0 * z_body[:, 1], 14.0 * z_body[:, 0]
    error = yaw - jnp.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
    yaw_rate = jnp.clip(5.5 * jnp.arctan2(jnp.sin(error), jnp.cos(error)), -2.5, 2.5)
    # Convert world heading rate to body r, accounting for the pitch command.
    r = (yaw_rate * (1 - rotation[:, 2, 0] ** 2) - q * rotation[:, 2, 1]) / jnp.maximum(
        rotation[:, 2, 2], 0.25
    )
    return jnp.clip(jnp.stack((thrust, p, q, r), axis=-1), ph.LOW, ph.HIGH)


def step(x: Array, ref: Array, yaw: Array) -> tuple[Array, Array, Array]:
    """Advance 20 ms and return the state, three 150 Hz states and held CTBR."""
    u = command(x, ref, yaw)
    domain = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (len(x), 4))
    new, ticks = ph.step(x, u, domain)
    return new, ticks, u
