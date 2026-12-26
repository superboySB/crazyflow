"""Batched JAX observations, camera diagnostics and task reward for S1–S13."""

import math

import jax
import jax.numpy as jnp

from . import physics as ph
from .amp import features as features
from .viewer import HEIGHT, HFOV, VFOV

# World-horizontal bisectors at 6°, 18°, ..., 354°. No yaw rotation.
_ANGLES = (jnp.arange(30) + 0.5) * (2 * jnp.pi / 30)
_DIRECTIONS = jnp.stack((jnp.cos(_ANGLES), jnp.sin(_ANGLES)), axis=-1)
_HALF_FOV = jnp.array([math.tan(math.radians(fov / 2)) for fov in (HFOV, VFOV)])
_FRAME_LIMIT = math.radians(20)


def sectors(x: jax.Array, obs: jax.Array) -> jax.Array:
    """Minimum signed gap along each half-ray, limited by its box exit distance."""
    p = x[:, None, :2]
    direction = _DIRECTIONS
    # The 90° and 270° rays have zero x component. Ignore the parallel wall.
    parallel = jnp.abs(direction) < 1e-6
    exit_t = (10.0 * jnp.sign(direction) - p) / jnp.where(parallel, 1.0, direction)
    wall = jnp.maximum(0.0, jnp.min(jnp.where(parallel, jnp.inf, exit_t), axis=-1))
    if obs.shape[1] == 0:
        return wall

    delta = obs[:, :, :2] - p
    dx, dy = delta[:, :, 0:1], delta[:, :, 1:2]
    ux, uy = direction[:, 0], direction[:, 1]
    # For a center behind the ray, the infimum occurs at the ray origin.
    forward = dx * ux + dy * uy > 0
    gap = jnp.where(forward, jnp.abs(dx * uy - dy * ux), jnp.hypot(dx, dy))
    radius = obs[:, :, 2:3]
    pillar = jnp.min(jnp.where(radius > 0, gap - radius, jnp.inf), axis=1)
    return jnp.minimum(pillar, wall)


def observation(x: jax.Array, prev: jax.Array, h: jax.Array, obs: jax.Array) -> jax.Array:
    """Raw S12 [B,58]. History is subject minus drone, newest world sample first."""
    return jnp.concatenate(
        (
            ph.rotation(x)[:, :2].reshape(-1, 6),
            x[:, 7:13],
            prev,
            h.reshape(-1, 12),
            sectors(x, obs),
        ),
        axis=-1,
    )


def _occluded(x: jax.Array, rel: jax.Array, obs: jax.Array) -> jax.Array:
    """Intersect the finite line-of-sight segment with the cylinders' height slab and disks."""
    if obs.shape[1] == 0:
        return jnp.zeros(x.shape[0], dtype=bool)
    z, dz = x[:, 2:3], rel[:, 2:3]
    safe = jnp.where(dz == 0, 1.0, dz)
    floor, top = -z / safe, (HEIGHT - z) / safe
    lo = jnp.maximum(0.0, jnp.where(dz == 0, 0.0, jnp.minimum(floor, top)))
    hi = jnp.minimum(1.0, jnp.where(dz == 0, 1.0, jnp.maximum(floor, top)))
    overlaps = (lo <= hi) & ((dz != 0) | ((z >= 0) & (z <= HEIGHT)))

    ray = rel[:, None, :2]
    centers = obs[:, :, :2] - x[:, None, :2]
    t = jnp.sum(centers * ray, axis=-1) / jnp.maximum(jnp.sum(ray**2, axis=-1), 1e-16)
    residual = centers - jnp.clip(t, lo, hi)[..., None] * ray
    radius = obs[:, :, 2]
    return jnp.any(overlaps & (radius > 0) & (jnp.sum(residual**2, axis=-1) <= radius**2), axis=1)


def _pillar_gaps(x: jax.Array, obs: jax.Array) -> jax.Array:
    delta = obs[:, :, :2] - x[:, None, :2]
    radius = obs[:, :, 2]
    return jnp.where(radius > 0, jnp.linalg.norm(delta, axis=-1) - radius, jnp.inf)


def metrics(x: jax.Array, rel: jax.Array, obs: jax.Array) -> dict[str, jax.Array]:
    """Per-frame geometry for the fixed +X pinhole camera. Use image_valid for image errors."""
    body = (ph.rotation(x).mT @ rel[..., None])[..., 0]
    forward = body[:, 0]
    distance = jnp.linalg.norm(rel, axis=-1)
    # atan2 is equivalent to acos of the normalized dot product away from zero
    # and preserves small angles even in float32. Use 90° for coincident centers.
    angle = jnp.arctan2(jnp.hypot(body[:, 1], body[:, 2]), forward)
    angle = jnp.where(distance > 0, angle, jnp.pi / 2)
    in_view = (forward > 0) & jnp.all(jnp.abs(body[:, 1:]) <= forward[:, None] * _HALF_FOV, axis=1)
    projectable = forward > 1e-6
    depth = jnp.where(projectable, forward, 1.0)
    xy = -body[:, 1:] / (depth[:, None] * _HALF_FOV)
    xy = jnp.where(projectable[:, None], xy, 0.0)

    walls = jnp.minimum(
        10 - jnp.max(jnp.abs(x[:, :2]), axis=1), jnp.minimum(x[:, 2], HEIGHT - x[:, 2])
    )
    pillars = jnp.min(_pillar_gaps(x, obs), axis=1, initial=jnp.inf)
    gap = jnp.minimum(jnp.minimum(walls, pillars), distance - 0.22) - 0.075
    return {
        "distance": distance,
        "framing_rad": angle,
        "standoff_error": jnp.abs(distance - 1.0),
        "image_error": jnp.linalg.norm(xy, axis=1),
        "image_valid": projectable,
        "image_x": xy[:, 0],
        "image_y": xy[:, 1],
        "in_view": in_view,
        "occluded": _occluded(x, rel, obs),
        "min_clearance": gap,
    }


def _plateau(
    error: jax.Array, limit: float, zero: float, peak: float, continuous: bool
) -> jax.Array:
    tail = (zero - error) / (zero - limit)
    # The printed tail starts at 1. Optionally match it to the full reward.
    return jnp.where(error < limit, peak, tail * jnp.where(continuous, peak, 1.0))


def reward_terms(
    x: jax.Array,
    u: jax.Array,
    prev: jax.Array,
    rel: jax.Array,
    obs: jax.Array,
    crash: jax.Array,
    success: jax.Array,
    *,
    continuous: bool = False,
) -> dict[str, jax.Array]:
    """Eight unscaled task terms. The caller supplies the substep contact and timeout flags."""
    m = metrics(x, rel, obs)
    rates = x[:, 10:13]
    delta = u - prev
    speed = jnp.linalg.norm(x[:, 7:10], axis=1)
    return {
        "tracking": _plateau(m["standoff_error"], 1.0, 4.0, 2.0, continuous),
        "framing": _plateau(m["framing_rad"], _FRAME_LIMIT, math.pi, 2.5, continuous),
        "avoidance": 1.5 * (1 - jnp.sum(jnp.exp(-_pillar_gaps(x, obs)), axis=1)),
        "body_rates": -1e-4 * jnp.sum(rates**2 * jnp.array([5e-4, 5e-4, 2e-4]), axis=1),
        "smoothness": -2e-4 * jnp.sum(jnp.abs(delta) + delta**2, axis=1),
        "visibility": jnp.where(m["in_view"], jnp.where(m["occluded"], -1.0, 0.0), -6.0),
        "crash": jnp.where(crash, -50 * speed - 10, 0.0),
        "success": jnp.where(jnp.logical_and(success, jnp.logical_not(crash)), 20.0, 0.0),
    }


def reward(
    x: jax.Array,
    u: jax.Array,
    prev: jax.Array,
    rel: jax.Array,
    obs: jax.Array,
    crash: jax.Array,
    success: jax.Array,
    *,
    continuous: bool = False,
) -> jax.Array:
    """Return the raw S1–S11 task reward [B], before optional AMP weighting."""
    terms = reward_terms(x, u, prev, rel, obs, crash, success, continuous=continuous)
    return sum(terms.values())
