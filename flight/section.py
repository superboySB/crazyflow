"""Finite-thickness wall intersection for independent oblique-flight diagnostics."""

from itertools import product

import jax.numpy as jnp
from jax import Array

from zuanfeng import physics, task

SIGNS = tuple(product((-1.0, 1.0), repeat=3))
EDGES = tuple((i, i + j) for j in (1, 2, 4) for i in range(8) if not i & j)


def clipped(pos: Array, g: Array) -> tuple[Array, Array]:
    """Keep inside corners and intersections of twelve box edges with both wall faces."""
    v = pos[..., None, :] + jnp.einsum("...ij,nj->...ni", g, jnp.asarray(SIGNS))
    i, j = jnp.asarray(EDGES).T
    a, b = v[..., i, :], v[..., j, :]
    delta = b - a
    points = [v[..., 1:]]
    valid = [jnp.abs(v[..., 0]) <= task.WALL_HALF]
    dx = delta[..., 0]
    for t in (-task.WALL_HALF, task.WALL_HALF):
        u = (t - a[..., 0]) / jnp.where(dx != 0.0, dx, 1.0)
        points.append(a[..., 1:] + u[..., None] * delta[..., 1:])
        valid.append((dx != 0.0) & (u >= 0.0) & (u <= 1.0))
    return jnp.concatenate(points, axis=-2), jnp.concatenate(valid, axis=-1)


def signed_margin(states: Array, roll: Array, outline: tuple, disc: Array, to_gate: Array) -> Array:
    """Positive when the entire projected wall section lies inside a simple aperture.

    Each edge of the clipped solid is either an original box edge or a cut
    along a box face. Its image therefore has normal perpendicular to a projected
    generator or parallel to the in-plane component of a face normal. These six
    axes and the tested boundary edge normal suffice by the separating axis theorem.
    """
    frame = task.frame(roll) @ to_gate
    pos = (frame @ states[..., :3, None])[..., 0]
    g = (frame @ physics.rotation(states)) * task.BOX
    pts, valid = clipped(pos, g)
    v, n, _, active = outline
    p = jnp.where(valid[..., None], pts, 0.0).sum(-2) / jnp.maximum(
        valid.sum(-1, keepdims=True), 1.0
    )
    rel = v - p[..., None, :]
    spans = (rel[..., 1] > 0) != (jnp.roll(rel[..., 1], -1, axis=-1) > 0)
    orient = (n * rel).sum(-1)
    inside = (active & spans & ((orient > 0) == (n[..., 0] > 0))).sum(-1) % 2 == 1
    axes = jnp.concatenate([jnp.stack([g[..., 2, :], -g[..., 1, :]], -2), g[..., 1:, :]], -1)
    length = jnp.sqrt((axes**2).sum(-2))
    axes = axes / jnp.maximum(length[..., None, :], 1.0e-10)

    def extents(ax: Array) -> tuple[Array, Array]:
        a = pts @ ax
        return (
            jnp.min(jnp.where(valid[..., None], a, jnp.inf), -2),
            jnp.max(jnp.where(valid[..., None], a, -jnp.inf), -2),
        )

    lo, hi = extents(axes)
    a = v @ axes
    b = jnp.roll(a, -1, axis=-2)
    gap_axis = jnp.maximum(
        jnp.minimum(a, b) - hi[..., None, :], lo[..., None, :] - jnp.maximum(a, b)
    )
    split = jnp.where(length[..., None, :] > 1.0e-10, gap_axis, -jnp.inf).max(-1)
    lo, hi = extents(n.swapaxes(-2, -1))
    wall = (v * n).sum(-1)
    gap = jnp.maximum(split, jnp.maximum(lo - wall, wall - hi))
    margin = jnp.where(active, gap, jnp.inf).min(-1)
    margin = jnp.where(inside, margin, -jnp.abs(margin))
    r2 = ((pts - disc[..., None, :2]) ** 2).sum(-1)
    radial = jnp.sqrt(jnp.where(valid, r2, 0.0).max(-1))
    margin = jnp.where(disc[..., 2] > 0, disc[..., 2] - radial, margin)
    return jnp.where(valid.any(-1), margin, jnp.inf)
