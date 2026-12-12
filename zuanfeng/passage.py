"""Training loss for a rotating airframe crossing a narrow aperture.

The loss samples the flight at fixed fractions of the wall overlap and at the
original physics ticks. Evaluation uses only the original ticks in task.assess.
"""

import argparse

import jax
import jax.numpy as jnp
from jax.lax import stop_gradient as detach

from . import physics as ph
from . import task
from .rollout import Trace

type _Crossings = tuple[jax.Array, jax.Array, jax.Array]
type _Metrics = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def _interpolate(x: jax.Array, index: jax.Array, alpha: jax.Array) -> jax.Array:
    """Interpolate each flight between state indices index - 1 and index."""
    batch = jnp.arange(x.shape[1])
    left = x[index - 1, batch]
    right = x[index, batch]
    return left + alpha[..., None] * (right - left)


def at_gate(x: jax.Array, fractions: jax.Array, time_grad: float = 1.0) -> _Crossings:
    """Find the first forward crossing of each requested section in each flight.

    Given states of shape (ticks, batch, 17), return states, one-based fractional
    tick times and validity masks with leading axes (sections, batch). Fractions
    -1, 0 and 1 denote the start of wall overlap, centre crossing and exit.
    Missing sections receive a finite fallback sample.
    The time_grad multiplier scales only the derivative of the crossing time.
    """
    # The projected half-length changes as the body rotates.
    radius = task.WALL_HALF + jnp.abs(ph.rotation(x)[..., 0, :]) @ task.BOX

    def at(frac: jax.Array) -> _Crossings:
        g = x[..., 0] - frac * radius
        cross = (g[:-1] < 0) & (g[1:] >= 0)
        hit = cross.any(0)
        nearest = jnp.clip(jnp.argmin(jnp.abs(g), 0), 1, len(x) - 1)
        idx = jnp.where(hit, 1 + cross.argmax(0), nearest)
        k = jnp.arange(x.shape[1])
        left = g[idx - 1, k]
        # Limit sensitivity when the plane-relative advance is below 3 mm per tick.
        alpha = jnp.clip(-left / jnp.maximum(g[idx, k] - left, 0.003), 0.0, 1.0)
        t = detach(alpha) + time_grad * (alpha - detach(alpha))
        return _interpolate(x, idx, t), idx + t, hit

    return jax.vmap(at)(fractions)


def at_time(x: jax.Array, t: jax.Array) -> jax.Array:
    """Sample at one-based fractional tick times, clamped to each flight's endpoints."""
    index = jnp.clip(jnp.floor(t).astype(int), 1, len(x) - 1)
    return _interpolate(x, index, jnp.clip(t - index, 0.0, 1.0))


def event_loss(tr: Trace, scene: task.Scene, a: argparse.Namespace) -> tuple[jax.Array, _Metrics]:
    """Train alignment and clearance at entry, centre, exit and intermediate sections.

    Return the robust batch loss and mean tracking cost, alignment cost, clearance
    penalty and centre crossing speed in metres per second.
    """
    x = tr.ticks.reshape((-1, len(scene.roll), 17))
    basis = task.frame(scene.roll)
    gate, t, valid = at_gate(x, jnp.linspace(-1.0, 1.0, 9), getattr(a, "time_grad", 0.6))
    mid = len(gate) // 2
    vx = gate[mid, :, 7]
    gate_r = basis @ ph.rotation(gate)
    local = (basis @ gate[..., :3, None])[..., 0]
    short_v = (basis @ gate[..., 7:10, None])[..., 2, 0]
    # Measure mean short-axis acceleration over the overlap, including motor lag and wind.
    dt = jnp.maximum((t[-1] - t[0]) * ph.H, 0.02)
    acc = (short_v[-1] - short_v[0]) / dt
    terms = (
        a.vpen * (vx - a.vx) ** 2
        + a.lat * jnp.mean(local[..., 1] ** 2, axis=0)
        + a.center * local[mid, :, 2] ** 2
        + a.speed * short_v[mid] ** 2
        + a.angle * jnp.mean(jnp.sum(gate_r[..., 2, :2] ** 2, -1), axis=0)
        + a.rates * jnp.mean(jnp.sum(gate[..., 10:12] ** 2, -1), axis=0)
        + getattr(a, "acc", 0.003) * acc**2
    )

    # Estimate how much roll can still be completed before crossing with a 6 rad/s
    # rate limit and 50 rad/s² braking. Reaching zero rate from the limit takes 120 ms.
    h = jnp.array([0.08, 0.12, 0.16, 0.20])[:, None]
    earlier = at_time(x, t[mid] - h / ph.H)
    pose = basis @ ph.rotation(earlier)
    angle = jnp.arctan2(pose[..., 2, 1], pose[..., 2, 2])
    allowable = jnp.where(h < 0.12, 25 * h * h, 6 * (h - 0.06))
    lag = jax.nn.relu(-jnp.sign(scene.roll) * angle - allowable)
    terms = terms + getattr(a, "early", 4.0) * jnp.mean(lag**2, 0)

    overlap, margin = task.geometry(x, scene.roll, scene.half)
    support = (jnp.abs(gate_r) @ task.BOX)[..., 1:]
    continuous = jnp.min(scene.half - jnp.abs(local[..., 1:]) - support, -1)

    def penalty(m: jax.Array) -> jax.Array:
        # Use 5 mm units and focus the gradient on the largest clearance deficits.
        frac = (a.reserve - m) / 0.005
        w = detach(jax.nn.softmax(frac / a.temp, axis=0))
        deficit = a.temp * jax.nn.softplus(frac / a.temp)
        return jnp.sum(w * 2 * (jnp.sqrt(1 + deficit**2) - 1), axis=0)

    exact = penalty(jnp.where(overlap, margin, 1.0))
    event = penalty(jnp.where(valid, continuous, 1.0))
    impact = a.clearance * (0.4 * exact + 0.6 * event)
    track = a.tracking * tr.cost.mean(0)

    # Without a centre crossing, guide the aircraft forward using the reference path.
    missing = ~valid[mid]
    recover = jax.nn.relu(0.25 - x[-1, :, 0]) ** 2 + jax.nn.relu(-1.35 - x[..., 2].min(0)) ** 2
    total = jnp.where(missing, 0.5 * tr.cost.mean(0) + 0.2, terms + impact + track) + 0.35 * recover
    robust = a.delta * jnp.log1p(total / a.delta)
    if a.edge:
        robust *= 1 + a.edge * ((scene.roll * 6 / jnp.pi) ** 2 - 1 / 3)
    return robust.mean(), (track.mean(), terms.mean(), impact.mean(), vx.mean())
