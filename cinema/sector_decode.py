"""Infer short-range first hits from S12 signed gaps for unit-radius pillars."""

import math

import jax
import jax.numpy as jnp
import numpy as np

_HALF = math.pi / 30
_EPS = 1.5e-5  # Float32 consistency tolerance for noiseless simulator gaps, metres.
_MISS = 30.0
_MAX_RADIUS_SQ = 7.0**2  # Ignore candidates with centre distance >= 7 m.
_ANGLES = np.arange(30) * (2 * _HALF)
_DIFF = _ANGLES[None, :] - _ANGLES[:, None]
_SIN = jnp.asarray(np.sin(_DIFF), dtype=jnp.float32)
_COS = jnp.asarray(np.cos(_DIFF), dtype=jnp.float32)


def _axes(angle):
    c, s = np.cos(angle), np.sin(angle)
    return jnp.asarray(np.stack((c, s, -c, -s), axis=1), dtype=jnp.float32)


_GAP_AXES = _axes(_ANGLES + _HALF)
_HIT_AXES = _axes(_ANGLES)


def _wall_hits(gaps):
    # Each positive ray/normal dot product gives a lower bound on wall distance.
    # Claim a wall only if two distinct cosines attain the same bound. Reflected
    # rays with equal cosines can agree spuriously on a constant pillar gap.
    planes = jnp.where(_GAP_AXES > 1e-5, _GAP_AXES * gaps[..., None], -100.0)
    bound = planes.max(1, keepdims=True)
    support = (planes >= bound - _EPS) & (_GAP_AXES > 1e-5)
    largest = jnp.max(jnp.where(support, _GAP_AXES, 0.0), 1)
    smallest = jnp.min(jnp.where(support, _GAP_AXES, 2.0), 1)
    distance = jnp.where(largest - smallest > 1e-4, bound[:, 0], _MISS)
    return jnp.min(distance[:, None] / jnp.maximum(_HIT_AXES, 1e-6), axis=-1)


def ranges(signed_gap: jax.Array) -> jax.Array:
    """Map [B,30] S12 gaps at 6°+12°i to approximate [B,30] distances at 12°i.

    Coordinates are world-horizontal, in metres. Only noiseless gaps from
    unit-radius pillars and axis-aligned walls are supported. A value of 30
    includes unresolved directions. See docs/decode.md for failure cases.
    """
    if signed_gap.ndim != 2 or signed_gap.shape[1] != 30:
        raise ValueError("expected signed gaps shaped [B,30]")
    # The discrete hypothesis selection has no useful state derivative.
    gaps = jax.lax.stop_gradient(jnp.asarray(signed_gap, dtype=jnp.float32))
    q = gaps + 1.0
    # For every ray the centre-to-ray distance is at most the centre distance.
    max_q = jnp.max(q, axis=1, keepdims=True)
    lower_sq = jnp.maximum(max_q - _EPS, 1.0) ** 2
    best_sq = jnp.full_like(q, _MAX_RADIUS_SQ)
    bx, by = jnp.zeros_like(q), jnp.zeros_like(q)

    for n in (1, 2, 3):
        # Pair ending at i. In its bisector frame a=|xs+yc| and b=|xs-yc|
        # for a shared forward centre (x,y). Test both sign assignments.
        a, b = jnp.roll(q, n, 1), q
        c, s = math.cos(_HALF * n), math.sin(_HALF * n)
        x = jnp.stack(((a + b) / (2 * s), jnp.abs(a - b) / (2 * s)), 1)
        y = jnp.stack(((a - b) / (2 * c), jnp.sign(a - b) * (a + b) / (2 * c)), 1)
        radius_sq = x * x + y * y
        valid = (x * c > s * jnp.abs(y)) & (radius_sq >= lower_sq[:, None])
        valid &= radius_sq < best_sq[:, None]

        # The candidate must not contradict a smaller observed envelope.
        # Require third-ray support or a centre at the observed maximum q.
        confirmed = radius_sq <= (max_q[:, None] + _EPS) ** 2
        for j in range(-2, n + 3):
            if j in (0, n):
                continue
            angle = (2 * j - n) * _HALF
            cj, sj = math.cos(angle), math.sin(angle)
            error = jnp.abs(y * cj + x * sj) - jnp.roll(q, j, 1)[:, None]
            if j < 0 or j > n:
                # Rear rays give only the centre-distance bound checked above.
                error = jnp.where(x * cj - y * sj > 0, error, 1.0)
            valid &= error >= -_EPS
            confirmed |= error < _EPS
        valid &= confirmed

        # Rotate to the output frame at 12°i. Keep the nearest centre per i.
        turn = (n - 1) * _HALF
        for k in (0, 1):
            use = valid[:, k] & (radius_sq[:, k] < best_sq)
            bx = jnp.where(use, x[:, k] * math.cos(turn) + y[:, k] * math.sin(turn), bx)
            by = jnp.where(use, y[:, k] * math.cos(turn) - x[:, k] * math.sin(turn), by)
            best_sq = jnp.where(use, radius_sq[:, k], best_sq)

    # Project all accepted centres onto all 30 output rays. Empty slots have
    # zero coordinates and fail the strictly forward condition.
    x, y = bx[..., None], by[..., None]
    along = x * _COS + y * _SIN
    side = y * _COS - x * _SIN
    root = along - jnp.sqrt(jnp.maximum(1.0 - side**2, 0.0))
    hits = jnp.where((along > 0) & (jnp.abs(side) < 1.0), root, _MISS)
    return jnp.minimum(hits.min(1), _wall_hits(gaps)).clip(0.0, _MISS)
