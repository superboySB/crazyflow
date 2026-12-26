"""SingleJuggle scorekeeper at the original 50 Hz observation boundaries."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .physics import DT, LIGHT, OFFSET, ORIGINAL, RACKET, RADIUS, G, advance, disk, initialize
from .policy import RATE, act, observe

STEPS = 500
SUITES = ("nominal", "elastic", "gust", "lag", "original")


class Record(NamedTuple):
    pose: jax.Array
    speed: jax.Array
    cmd: jax.Array
    reward: jax.Array
    contacts: jax.Array
    hit: jax.Array
    true_hit: jax.Array
    high: jax.Array
    wrong: jax.Array
    alive: jax.Array
    terminated: jax.Array


def reset(key, n, physical, suite):
    if suite not in SUITES:
        raise ValueError(suite)
    u = jax.random.uniform(key, (n, 15), minval=-1.0, maxval=1.0)
    pos = jnp.array([0.0, 0.0, 1.0]) + u[:, :3] * jnp.array([0.07, 0.07, 0.1])
    ball = jnp.array([0.0, 0.0, 1.75]) + u[:, 3:6] * jnp.array([0.07, 0.07, 0.25])
    w = initialize(pos, ball, jnp.zeros_like(pos), physical)
    restitution = jnp.full((n, 1), 0.8)
    wind = jnp.zeros_like(pos)
    if suite in ("elastic", "gust"):
        restitution = 0.85 + 0.15 * u[:, 6:7]
    if suite == "gust":
        wind = u[:, 7:10] * jnp.array([0.25, 0.25, 0.12])
        w = w._replace(speed=u[:, 10:13] * jnp.array([0.08, 0.08, 0.0]))
        physical = {**physical, "mass": physical["mass"] * (1.0 + 0.01 * u[:, 13:14])}
    return w, physical, wind, restitution


def near(w):
    _, _, h, _, radius2 = disk(w.pos, w.quat, w.ball)
    return ((h >= OFFSET) & (h <= OFFSET + 2 * RADIUS) & (radius2 <= RACKET**2))[:, 0], jnp.sqrt(
        radius2[:, 0]
    )


def norm(x):
    return jnp.linalg.norm(x, axis=-1)


def events(w, new, step, last_hit, gap):
    was_near, _ = near(w)
    is_near, distance = near(new)
    delta = new.speed - w.speed
    change = (delta[:, 2] > 9.8 * DT) | (norm(delta[:, :2]) > 0.5)
    age = step - last_hit
    hit = (was_near | is_near) & change & (age > 3)
    true_hit = hit & (age > gap)
    wrong = hit & (age <= 15)
    high = (
        (w.speed[:, 2] >= 0)
        & (new.speed[:, 2] < 0)
        & (new.ball[:, 2] > 1.60)
        & (new.ball[:, 2] < 1.85)
    )
    z = new.pos[:, 2]
    good = (z > 0.85) & (z < 1.15) & true_hit
    obs = observe(new)
    yaw = jnp.arctan2(obs[:, 7], obs[:, 6])
    scale = jnp.array([1 / RATE, 1 / RATE, 1 / RATE, 2 / 0.8])
    error = norm((new.prev_cmd - w.prev_cmd) * scale)
    # The upstream launcher disables spin, so reward_score * reward_spin vanishes.
    reward = (
        50.0 * good
        + 50.0 * high
        + 1.0 / (1.0 + norm(new.pos[:, :2] - new.ball[:, :2]))
        + 10.0 * jnp.exp(-5.0 * distance) * true_hit
        - norm(new.pos[:, :2])
        - 10.0 * jnp.abs(yaw)
        + 2.0 * jnp.exp(-error) * (step > 1)
    )
    done = (
        (z < 0.3)
        | (z > 3.5)
        | (new.ball[:, 2] < 0.2)
        | (new.ball[:, 2] > 4.0)
        | (jnp.abs(new.ball[:, :2]) > 2.0).any(-1)
        | wrong
    )
    return hit, true_hit, high, wrong, reward, done


def rollout(weights, key, n, physical, control, suite, gap=35, steps=STEPS, ball_mass=None):
    mass = (ORIGINAL if suite == "original" else LIGHT) if ball_mass is None else ball_mass
    w, plant, wind, restitution = reset(key, n, physical, suite)
    nominal = physical["mass"]
    ratio = mass / nominal

    def step(carry, i):
        w, last_up, estimate, alive, last_hit, pending, old_vel, old_speed = carry
        obs = observe(w)
        if suite == "lag":
            obs = obs.at[:, 3:6].set(old_vel).at[:, 21:].set(old_speed)
        cmd = act(weights, obs, last_up, w.prev_cmd, estimate, nominal, ratio)
        force = jnp.where((i >= 160) & (i < 325), -wind, wind)
        new, contacts = advance(w, cmd, plant, control, force, (mass, restitution))
        new = jax.tree.map(lambda x, y: jnp.where(alive[:, None], x, y), new, w)
        hit, true_hit, high, wrong, reward, done = events(w, new, i, last_hit, gap)
        # A vertical relative-speed estimate from the two observations, corrected
        # for half a tick of free fall. No simulator material value is exposed.
        pre = w.speed[:, 2:] - G * DT / 2
        post = new.speed[:, 2:] + G * DT / 2
        observed = (post - new.vel[:, 2:]) / jnp.maximum(w.vel[:, 2:] - pre, 0.1)
        updated = jnp.where(
            new.speed[:, 2:] - w.speed[:, 2:] > 1.0,
            jnp.clip(0.35 * pending + 0.65 * observed, 0.70, 1.0),
            pending,
        )
        estimate = pending if suite == "lag" else updated
        pose = jnp.concatenate([new.pos, new.quat, new.ball], -1)
        record = Record(
            pose,
            new.speed,
            cmd,
            reward * alive,
            contacts * alive,
            hit & alive,
            true_hit & alive,
            high & alive,
            wrong & alive,
            alive,
            alive & done,
        )
        return (
            new,
            obs[:, 12:14],
            estimate,
            alive & ~done,
            jnp.where(hit, i, last_hit),
            updated,
            w.vel,
            w.speed,
        ), record

    init = (
        w,
        observe(w)[:, 12:14],
        jnp.full((n, 1), 0.84),
        jnp.ones(n, bool),
        jnp.full(n, -999),
        jnp.full((n, 1), 0.84),
        w.vel,
        w.speed,
    )
    return jax.lax.scan(step, init, jnp.arange(1, steps + 1))[1]
