"""Gain scheduling from the SingleJuggle state, controlled at 50 Hz."""

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

from .physics import DIST, DT, G

HEIGHT = 0.89
APEX = 1.76
RATE = 10.0


def init_policy(key):
    def layer(k, a, b, scale=1.0):
        return jax.random.normal(k, (a, b)) * (scale / a**0.5), jnp.zeros(b)

    a, b, c = jax.random.split(key, 3)
    return layer(a, 10, 48), layer(b, 48, 48), layer(c, 48, 12, 0.03)


def observe(w):
    rot = Rotation.from_quat(w.quat).as_matrix()
    return jnp.concatenate(
        [w.pos, w.vel, *[rot[..., i] for i in range(3)], w.ball - w.pos, w.ball, w.speed], -1
    )


def predict(obs, restitution, ratio):
    ball = obs[:, 18:21]
    speed = obs[:, 21:]
    incoming = jnp.sqrt(jnp.maximum(speed[:, 2:] ** 2 + 2 * G * (ball[:, 2:] - HEIGHT - DIST), 0.5))
    t = jnp.clip((speed[:, 2:] + incoming) / G, 0.0, 1.3)
    point = ball[:, :2] + t * speed[:, :2]
    outgoing = (2 * G * (APEX - HEIGHT - DIST)) ** 0.5
    vz = ((1 + ratio) * outgoing - (restitution - ratio) * incoming) / (1 + restitution)
    nxy = (-speed[:, :2] - 0.72 * point) / (incoming + outgoing)
    target = point - nxy * DIST
    return t, target, nxy, jnp.clip(vz, -0.20, 1.1)


def act(weights, obs, last_up, last_cmd, restitution, mass, ratio):
    t, target, desired, vz = predict(obs, restitution, ratio)
    up = obs[:, 12:14]
    xy = target - obs[:, :2]
    velocity = obs[:, 3:5]
    dz = HEIGHT - obs[:, 2:3]
    v = obs[:, 5:6]
    tilt_rate = (up - last_up) / DT

    def norm2(x):
        return (x * x).sum(-1, keepdims=True)

    x = jnp.concatenate(
        [
            t * 3.0,
            jnp.exp(-10 * t),
            jnp.exp(-4 * t),
            vz * 2.0,
            dz * 6.0,
            v,
            norm2(up) * 10,
            norm2(xy) * 20,
            norm2(velocity),
            last_cmd[:, 3:] / (mass * G) - 1,
        ],
        -1,
    )
    for i, (kernel, bias) in enumerate(weights):
        x = x @ kernel + bias
        if i < 2:
            x = jnp.tanh(x)
    (kp, kd, ka, kw, kn, kv, kz, kdz, kf, kb, kt, ku) = jnp.split(x, 12, axis=-1)
    # The Crazyflow rate controller includes a levelling term (~7/s for small tilt).
    pitch_roll = (
        (58 + 60 * kp) * xy
        - (19 + 12 * kd) * velocity
        - (17 + 15 * ka) * up
        + kw * tilt_rate
        + (12 + 15 * kn) * desired
        + kv * obs[:, 21:23]
    )
    yaw = jnp.arctan2(obs[:, 7:8], obs[:, 6:7])
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    a, b = jnp.split(pitch_roll, 2, -1)
    rates = jnp.concatenate([s * a - c * b, c * a + s * b, -4 * yaw], -1)
    rates = RATE * jnp.tanh(rates / RATE)
    acceleration = (
        (28 + 40 * kz) * dz
        - (8 + 7 * kdz) * v
        + kf * 5 * vz
        + 6 * kb
        + kt * 4 * norm2(up)
        + ku * (last_cmd[:, 3:] / mass - G)
    )
    thrust = mass * (G + 7.6 * jnp.tanh(acceleration / 7.6))
    return jnp.concatenate([rates, thrust], -1)
