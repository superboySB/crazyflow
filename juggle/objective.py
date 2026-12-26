"""Truncated BPTT to one intercept. No contact surrogate is used during evaluation."""

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

from .physics import DIST, DT, LIGHT, G, advance, initialize
from .policy import APEX, HEIGHT, act, observe, predict


def sample(key, n, physical):
    u = jax.random.uniform(key, (n, 24), minval=-1.0, maxval=1.0)
    first = u[:, 0:1] < -0.05
    pos = jnp.where(
        first,
        jnp.array([0.0, 0.0, 1.0]) + u[:, 1:4] * jnp.array([0.07, 0.07, 0.1]),
        jnp.array([0.0, 0.0, 0.94]) + u[:, 1:4] * jnp.array([0.13, 0.13, 0.10]),
    )
    ball = jnp.where(
        first,
        jnp.array([0.0, 0.0, 1.75]) + u[:, 4:7] * jnp.array([0.07, 0.07, 0.25]),
        pos + jnp.array([0.0, 0.0, 0.19]) + u[:, 4:7] * jnp.array([0.04, 0.04, 0.085]),
    )
    speed = jnp.where(
        first, 0.0, jnp.array([0.0, 0.0, 3.2]) + u[:, 7:10] * jnp.array([0.32, 0.32, 0.56])
    )
    w = initialize(pos, ball, speed, physical)
    w = w._replace(
        vel=jnp.where(
            first, 0.0, jnp.array([0.0, 0.0, 0.1]) + u[:, 10:13] * jnp.array([0.7, 0.7, 0.6])
        ),
        quat=Rotation.from_rotvec(
            jnp.where(first, 0.0, u[:, 13:16] * jnp.array([0.14, 0.14, 0.06]))
        ).as_quat(),
        omega=jnp.where(first, 0.0, u[:, 16:19] * 6.0),
    )
    restitution = jnp.where(first, 0.84, 0.85 + 0.15 * u[:, 19:20])
    return w, restitution, u[:, 20:23] * 0.2


def loss(weights, key, n, physical, control):
    w, restitution, wind = sample(key, n, physical)
    mass = physical["mass"]
    ratio = LIGHT / mass
    obs = observe(w)
    t, *_ = predict(obs, restitution, ratio)

    def step(carry, i):
        w, up = carry
        obs = observe(w)
        cmd = act(weights, obs, up, w.prev_cmd, restitution, mass, ratio)
        new = advance(w, cmd, physical, control, wind)
        tilt = observe(new)[:, 12:14]

        def sq(x):
            return (x * x).sum(axis=-1, keepdims=True)

        # Interpolate the terminal state between the adjacent 50 Hz observations.
        prev_h = w.ball[:, 2:] - w.pos[:, 2:] - DIST
        next_h = new.ball[:, 2:] - new.pos[:, 2:] - DIST
        fraction = jnp.clip(prev_h / jnp.maximum(prev_h - next_h, 1.0e-4), 0.0, 1.0)

        def mix(x, y):
            return x + fraction * (y - x)

        position = mix(w.pos, new.pos)
        vel = mix(w.vel, new.vel)
        ball = mix(w.ball, new.ball)
        incoming = mix(w.speed, new.speed)
        outgoing = jnp.sqrt(jnp.maximum(2 * G * (APEX - ball[:, 2:]), 1.0))
        vz = ((1 + ratio) * outgoing + (restitution - ratio) * incoming[:, 2:]) / (1 + restitution)
        desired = (-incoming[:, :2] - 0.72 * ball[:, :2]) / jnp.maximum(
            outgoing - incoming[:, 2:], 1.0
        )
        attack = mix(obs[:, 12:14], tilt)
        distance = sq(position[:, :2] + DIST * attack - ball[:, :2])
        normal = sq(attack - desired)
        height = sq(position[:, 2:] - HEIGHT)
        speed = sq(vel[:, 2:] - vz)
        errors = jnp.concatenate((distance, normal, height, speed), -1)
        terminal = (
            9000 * distance
            + 950 * normal
            + 60 * height
            + 10 * speed
            + 0.35 * sq(vel[:, :2])
            + 0.006 * sq(new.omega)
        )
        end = (prev_h > 0.0) & (next_h <= 0.0)
        backup = (i == 45) & (next_h > 0.0)
        terminal = jnp.where(backup, terminal + 100.0 * next_h, terminal)
        end = end | backup
        running = 0.0004 * sq(cmd[:, :3]) + 0.003 * sq(
            (cmd - w.prev_cmd) * jnp.array([1.0, 1.0, 1.0, 12.0])
        )
        value = jnp.where(end, terminal, 0.0) + jnp.where(i < t / DT, running, 0.0)
        return (new, obs[:, 12:14]), (value, jnp.where(end, errors, 0.0))

    _, (cost, err) = jax.lax.scan(step, (w, obs[:, 12:14]), jnp.arange(46))
    return cost.sum(axis=0).mean(), jnp.sqrt(err.sum(axis=0).mean(axis=0))
