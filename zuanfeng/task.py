"""One fixed-horizon fly-through. Positions are relative to the aperture centre."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import physics as ph
from . import reference

N = ph.STEPS
BOX = jnp.array([0.07, 0.07, 0.02])  # cf21B_500.xml, col_box half extents
WIDTH = 0.64 * 0.14 / 0.34
HEIGHT = 0.055
WALL_HALF = 0.01 * 0.14 / 0.34


class Scene(NamedTuple):
    """Batched initial states, aperture geometry, disturbances, references and sensor keys."""

    initial: jax.Array
    roll: jax.Array
    half: jax.Array
    disturbances: jax.Array  # [time, ticks, batch, 5]
    ref: jax.Array  # [time+1, batch, 10]
    sensor_keys: jax.Array


def sample(
    key: jax.Array,
    batch: int,
    *,
    domain: float | jax.Array = 1.0,
    height: float | jax.Array = HEIGHT,
    roll: float | jax.Array | None = None,
    offset: tuple[float, float] | jax.Array | None = None,
    heading_jitter: float = 0.0,
    min_roll: float = 0.0,
    max_roll: float = 30.0,
) -> Scene:
    """Sample independent flights with optional gate roll and initial (y, z) overrides.

    Roll is in radians and distances are in metres. Domain scales the wind, torque
    multiplier and thrust efficiency variations. Per-flight domain and height arrays
    have shapes (batch, 1) and (batch,) respectively.
    The min_roll and max_roll bounds select the magnitude of gate roll in degrees.
    Heading jitter is a uniform initial yaw offset in ±radians, leaving world
    velocity and all other sampled quantities unchanged.
    """
    k1, k2, k3 = jax.random.split(key, 3)
    u = jax.random.uniform(k1, (batch, 12), minval=-1.0, maxval=1.0)
    pos = u[:, :3] * jnp.array([0.15, 0.18, 0.13]) + jnp.array([-1.5, 0.0, 0.0])
    if offset is not None:
        pos = pos.at[:, 1:].set(jnp.asarray(offset))
    vel = u[:, 3:6] * jnp.array([0.2, 0.15, 0.15]) + jnp.array([2.0, 0.0, 0.0])
    if roll is not None:
        tilt = jnp.full((batch,), roll, jnp.float32)
    elif min_roll == 0 and max_roll == 30:
        tilt = u[:, 6] * jnp.pi / 6
    else:
        magnitude = min_roll + (max_roll - min_roll) * jnp.abs(u[:, 6])
        tilt = jnp.deg2rad(jnp.copysign(magnitude, u[:, 6]))
    half = jnp.stack(
        [jnp.full((batch,), WIDTH * 0.5), jnp.broadcast_to(height * 0.5, (batch,))], -1
    )
    q = jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0]), (batch, 4))
    if heading_jitter:
        half_angle = 0.5 * heading_jitter * u[:, 10]
        q = q.at[:, 2:].set(jnp.stack((jnp.sin(half_angle), jnp.cos(half_angle)), axis=-1))
    motor = jnp.full((batch, 4), ph.rpm(ph.MASS * 9.81 / 4))
    x = jnp.concatenate((pos, q, vel, jnp.zeros_like(pos), motor), -1)
    alpha = jnp.exp(-ph.H)
    eps = jax.random.normal(k2, (N * ph.TICKS, batch, 3)) * 0.5 * jnp.sqrt(1 - alpha**2) * domain

    def ou(w: jax.Array, innovation: jax.Array) -> tuple[jax.Array, jax.Array]:
        y = alpha * w + innovation
        return y, y

    _, wind = jax.lax.scan(ou, jnp.zeros_like(pos), eps)
    ratio = 1 + 0.20 * u[:, 7:8] * domain
    initial = 1 - 0.075 * (1 + u[:, 8:9]) * domain
    decay = domain * (0.125 + 0.025 * u[:, 9:10]) / (80 * 15)
    eta = jnp.maximum(0.7, initial * (1 - decay) ** jnp.arange(1, N * ph.TICKS + 1)[:, None, None])
    d = jnp.concatenate((jnp.broadcast_to(ratio, eta.shape), eta, wind), -1)
    path = reference.plan(pos, vel, tilt, steps=N, dt=ph.DT)
    return Scene(x, tilt, half, d.reshape(N, ph.TICKS, batch, 5), path, jax.random.split(k3, N))


def frame(roll: float | jax.Array) -> jax.Array:
    """Rotate world coordinates into the gate's forward, wide and narrow axes."""
    s, c = jnp.sin(roll), jnp.cos(roll)
    z, o = jnp.zeros_like(s), jnp.ones_like(c)
    return jnp.stack(
        (jnp.stack((o, z, z), -1), jnp.stack((z, c, s), -1), jnp.stack((z, -s, c), -1)), -2
    )


def geometry(x: jax.Array, roll: jax.Array, half: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return wall overlap and signed aperture clearance for the full oriented box.

    Clearance is in metres. A nonpositive value during overlap counts as a collision.
    """
    basis = frame(roll)
    local = (basis @ x[..., :3, None])[..., 0]
    support = jnp.abs(basis @ ph.rotation(x)) @ BOX
    overlap = jnp.abs(local[..., 0]) <= WALL_HALF + support[..., 0]
    clearance = jnp.min(half - jnp.abs(local[..., 1:]) - support[..., 1:], axis=-1)
    return overlap, clearance


def cost(
    x: jax.Array,
    target: jax.Array,
    tilt: jax.Array,
    action: jax.Array,
    previous: jax.Array,
    time: int | jax.Array,
) -> jax.Array:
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


def assess(ticks: jax.Array, scene: Scene) -> dict[str, jax.Array]:
    """Score all flights at 150 Hz and report minimum clearance and one-based event times.

    The event is the first collision, or the first wall overlap for collision-free
    flights. A value of -1 means the aircraft never overlapped the wall.
    """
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
