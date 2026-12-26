"""Closed-loop cooperative ring search, intercept and local velocity constraints."""

import jax
import jax.numpy as jnp

from .task import nearby
from .task import norm as _norm

DIM = 26


@jax.custom_jvp
def norm(v):
    return _norm(v)


@norm.defjvp
def norm_jvp(primals, tangents):
    # Self-self displacements are exactly zero. Choose the zero subgradient there.
    (v,), (dv,) = primals, tangents
    length = _norm(v)
    return length, jnp.sum(v * dv, -1) / jnp.maximum(length, 1e-8)


def unit(v):
    return v / jnp.maximum(norm(v)[..., None], 1e-5)


def turn(v):
    return jnp.stack([-v[..., 1], v[..., 0]], -1)


def dot(a, b):
    return jnp.sum(a * b, -1)


def roles(pos):
    """Agents on opposite flanks sweep in opposite directions."""
    xy = pos[..., :2]
    side = dot(xy, turn(unit(xy.mean(1, keepdims=True))))
    return jnp.argsort(jnp.argsort(side, axis=1), axis=1).astype(float) - 1.0


def guidance(theta, role, pos, vel, prey_est, cyl):
    """Decision parameters learned by paired evolution strategies on entire episodes.

    All geometry used below comes from the team observation, with only three
    nearest cylinders per pursuer. No target state is used while it is hidden.
    """
    p = jnp.tanh(theta).T[..., None]
    xy = pos[..., :2]
    radial = unit(xy)
    rel = prey_est - pos
    xy_dist = norm(rel[..., :2])
    to_target = unit(prey_est[..., :2])
    angle = jnp.arctan2(dot(turn(radial), to_target), dot(radial, to_target))
    # A flank commits to a sweep until close enough to attack directly.
    step = 0.44 + 0.22 * p[0]
    switch = 0.44 + 0.40 * p[1]
    side = jnp.where(role == 0, jnp.where(angle > 0, 1.0, -1.0), role)
    theta_ref = jnp.where(
        (side * angle > 0) | (jnp.abs(angle) < switch), jnp.clip(angle, -step, step), side * step
    )
    aim = radial * jnp.cos(theta_ref)[..., None] + turn(radial) * jnp.sin(theta_ref)[..., None]
    obstacles = nearby(pos, cyl)
    centers = xy[:, :, None] + obstacles
    # Pass inside edge pillars; a fixed ring would go straight through them.
    edge = norm(centers) > 0.53
    ahead = dot(turn(radial)[:, :, None], unit(centers)) * jnp.sign(theta_ref)[..., None]
    edge_seen = jnp.any(
        edge
        & (dot(radial[:, :, None], unit(centers)) > 0.53)
        & (ahead > -0.23 + 0.15 * p[25, ..., None]),
        axis=-1,
    )
    radius = jnp.where(edge_seen, 0.435 + 0.075 * p[2], 0.752 + 0.07 * p[3])
    route = aim * radius[..., None] - xy
    direct = jnp.clip((0.67 + 0.24 * p[4] - xy_dist) * 4.5, 0, 1)
    goal = direct[..., None] * rel[..., :2] + (1 - direct[..., None]) * route
    speed = 1.12 + 0.43 * p[5]
    vxy = unit(goal) * jnp.minimum(speed, (4.2 + 2.0 * p[6]) * norm(goal))[..., None]
    # XY speed and angular lead adapt to remaining separation.
    vxy *= (1 + p[18] * 0.28 * role + p[19] * 0.25 * (role == 0))[..., None]
    vxy += (0.12 + 0.28 * p[20])[..., None] * side[..., None] * turn(radial) * direct[..., None]
    vxy += p[21][..., None] * 0.17 * radial * direct[..., None]
    # Assign vertical offsets for deconfliction when sweeps meet.
    z_ref = prey_est[..., 2]
    # Split in height when multiple drones converge.
    layer = jnp.where(role == 0, 1.0, jnp.where(role > 0, -1.0, 0.0))
    future = xy + 0.22 * vel[..., :2]
    gap = norm(future[:, :, None, :] - future[:, None, :, :]) + jnp.eye(3)[None] * 2
    tight = jnp.clip((0.58 + 0.2 * p[24] - gap.min(-1)) / 0.24, 0.0, 1.0)
    offset = layer * (0.075 + 0.07 * p[16] + (0.18 + 0.06 * p[7]) * tight)
    dz = (z_ref - 0.60) * (0.4 + 0.8 * p[17]) + 0.10 * p[22] + 0.09 * p[23] * role
    z = jnp.clip(z_ref + dz, 0.36, 0.84) + offset
    z = jnp.clip(z, 0.09, 1.11)
    vz = jnp.clip((z - pos[..., 2]) * (5.0 + 2.8 * p[8]), -0.7, 0.7)
    desired = jnp.concatenate([vxy, vz[..., None]], -1)
    # Linearized separation constraints at the predicted braking point.
    lag = 0.155 + 0.04 * p[9]
    look = pos + lag[..., None] * vel
    sep = look[:, :, None, :] - look[:, None, :, :]
    distance = norm(sep)
    repel = jnp.maximum(0.235 + 0.04 * p[10, ..., None] - distance, 0)
    desired += jnp.sum(unit(sep) * repel[..., None], 2) * (9.0 + 4.0 * p[11])[..., None]
    obs_dir = obstacles - lag[..., None, None] * vel[:, :, None, :2]
    margin = norm(obs_dir) - (0.252 + 0.035 * p[12])[..., None]
    wall = 0.818 + 0.048 * p[13] - norm(look[..., :2])
    horizon = 0.26 + 0.12 * p[14]
    v = desired[..., :2]
    out = unit(look[..., :2])
    obstacle_normal = unit(obs_dir)
    towards = dot(v[:, :, None], obstacle_normal) - margin / horizon[..., None]
    v -= jnp.sum(jnp.maximum(towards, 0)[..., None] * obstacle_normal, 2)
    v -= out * jnp.maximum(dot(v, out) - wall / horizon, 0)[..., None]
    clipped = jnp.concatenate([v, desired[..., 2:3]], -1)
    return clipped / jnp.maximum(1.0, norm(clipped)[..., None] / (1.20 + 0.23 * p[15])[..., None])
