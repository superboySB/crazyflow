"""One fixed-horizon fly-through. Positions are relative to the aperture centre."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import physics as ph
from . import reference

N = ph.STEPS
BOX = jnp.array([0.07, 0.07, 0.02])  # cf21B_500.xml, col_box half extents
WALL_HALF = 0.01


class Scene(NamedTuple):
    initial: jax.Array
    roll: jax.Array
    half: jax.Array
    disturbances: jax.Array  # [time, ticks, batch, 5]
    ref: jax.Array  # [time+1, batch, 10]
    ff: jax.Array  # [time, batch, 4], physical commands
    sensor_keys: jax.Array


def sample(key, batch, *, domain=1.0, height=0.11, roll=None, offset=None):
    k1, k2, k3 = jax.random.split(key, 3)
    u = jax.random.uniform(k1, (batch, 12), minval=-1.0, maxval=1.0)
    pos = u[:, :3] * jnp.array([0.15, 0.18, 0.13]) + jnp.array([-1.5, 0.0, 0.0])
    if offset is not None:
        pos = pos.at[:, 1:].set(jnp.asarray(offset))
    vel = u[:, 3:6] * jnp.array([0.2, 0.15, 0.15]) + jnp.array([2.0, 0.0, 0.0])
    tilt = u[:, 6] * jnp.pi / 6 if roll is None else jnp.full((batch,), roll, jnp.float32)
    half = jnp.stack([jnp.full((batch,), 0.20), jnp.broadcast_to(height * 0.5, (batch,))], -1)
    q = jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (batch, 4))
    motor = jnp.full((batch, 4), ph.rpm(ph.MASS * 9.81 / 4))
    x = jnp.concatenate((pos, q, vel, jnp.zeros_like(pos), motor), -1)
    alpha = jnp.exp(-ph.H)
    eps = jax.random.normal(k2, (N * ph.TICKS, batch, 3)) * 0.5 * jnp.sqrt(1 - alpha**2) * domain

    def ou(w, innovation):
        y = alpha * w + innovation
        return y, y

    _, wind = jax.lax.scan(ou, jnp.zeros_like(pos), eps)
    ratio = 1 + 0.20 * u[:, 7:8] * domain
    initial = 1 - 0.075 * (1 + u[:, 8:9]) * domain
    decay = domain * (0.125 + 0.025 * u[:, 9:10]) / (80 * 15)
    eta = jnp.maximum(0.7, initial * (1 - decay) ** jnp.arange(1, N * ph.TICKS + 1)[:, None, None])
    d = jnp.concatenate((jnp.broadcast_to(ratio, eta.shape), eta, wind), -1)
    path = reference.plan(pos, vel, tilt, steps=N, dt=ph.DT)
    ff = reference.feedforward(path, dt=ph.DT)[:N] * jnp.array(
        [jnp.pi / 6, jnp.pi / 6, jnp.pi / 1.5, 1.0]
    )
    return Scene(x, tilt, half, d.reshape(N, ph.TICKS, batch, 5), path, ff, jax.random.split(k3, N))


def frame(roll):
    s, c = jnp.sin(roll), jnp.cos(roll)
    z, o = jnp.zeros_like(s), jnp.ones_like(c)
    return jnp.stack(
        (jnp.stack((o, z, z), -1), jnp.stack((z, c, s), -1), jnp.stack((z, -s, c), -1)), -2
    )


def geometry(x, roll, half):
    """Conservative enclosure of the entire oriented box while it overlaps the wall."""
    basis = frame(roll)
    local = (basis @ x[..., :3, None])[..., 0]
    support = jnp.abs(basis @ ph.rotation(x)) @ BOX
    overlap = jnp.abs(local[..., 0]) <= WALL_HALF + support[..., 0]
    clearance = jnp.min(half - jnp.abs(local[..., 1:]) - support[..., 1:], axis=-1)
    return overlap, clearance


def cost(x, target, tilt, action, previous, time):
    """Dense objective at t+1. Weight the short dimension and attitude near passage."""
    ep = x[..., :3] - target[..., :3]
    ev = x[..., 7:10] - target[..., 3:6]
    ea = ph.angles(x) - target[..., 6:8]
    err = (frame(tilt) @ x[..., :3, None])[..., 0]
    near = jnp.exp(-0.5 * ((time + 1 - 20) / 1.8) ** 2)
    tracking = jnp.sum(16 * ep**2 + 0.12 * ev**2, -1) + 0.6 * jnp.sum(ea**2, -1)
    passage = (
        320 * err[..., 2] ** 2
        + 12 * err[..., 1] ** 2
        + 12 * err[..., 0] ** 2
        + 1.2 * jnp.sum(ea**2, -1)
    )
    smooth = 0.06 * jnp.sum((action - previous) ** 2, -1) + 0.001 * jnp.sum(x[..., 10:13] ** 2, -1)
    return tracking + near * passage + smooth


def assess(ticks, scene):
    """Every 1/150 s, including entry and exit. Keep all failed episodes in the denominator."""
    states = ticks.reshape((-1,) + ticks.shape[-2:])
    overlap, margin = geometry(states, scene.roll, scene.half)
    hit = overlap & (margin <= 0)
    collision = hit.any(0)
    grounded = (states[..., 2] <= -1.5 + jnp.abs(ph.rotation(states)[..., 2, :]) @ BOX).any(0)
    valid = jnp.isfinite(states).all((0, 2))
    passed = (states[-1, :, 0] > 0.25) & overlap.any(0)
    success = passed & ~collision & ~grounded & valid
    event = jnp.where(collision, hit.argmax(0), overlap.argmax(0))
    margin = jnp.min(jnp.where(overlap, margin, jnp.inf), 0)
    return dict(
        success=success,
        collision=collision,
        passed=passed,
        grounded=grounded,
        valid=valid,
        margin=margin,
        event_tick=jnp.where(overlap.any(0), 1 + event, -1),
        event_frame=jnp.where(overlap.any(0), 1 + event // ph.TICKS, -1),
    )
