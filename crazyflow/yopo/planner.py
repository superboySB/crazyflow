"""YOPO-Simple's 15 motion primitives, quintic trajectories and training objective.

Reference: YOPO-Simple efb91d6, YOPO/{config,policy,loss}. A state consists of
three rows (position, velocity, acceleration), with XYZ in the last dimension.
Matrices rotate column vectors from the camera/body frame to the world frame.
The policy uses NHWC throughout, including its 3 x 5 grid of predictions.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax import Array

SPEED = 6.0
ACCEL = 6.0
RANGE = 5.0
GOAL_LENGTH = 2 * RANGE
DURATION = GOAL_LENGTH / SPEED
NUM_PRIMITIVES = 15
SAMPLES = 30
# These are the reference safety cost's threshold and exponential length scale.
# The ESDF is queried at the vehicle centre with no extra geometric inflation.
D0 = 1.2
DECAY = 0.6


def _lattice() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate Rz(yaw) Ry(-pitch) in *image* order, reversing lattice IDs."""
    yaw, pitch = np.meshgrid(np.arange(2, -3, -1) * 18.0, np.arange(1, -2, -1) * 20.0)
    yaw, pitch = np.deg2rad(yaw.ravel()), np.deg2rad(pitch.ravel())
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    rotation = np.array(
        [[cy * cp, -sy, -cy * sp], [sy * cp, cy, -sy * sp], [sp, np.zeros_like(cp), cp]]
    ).transpose(2, 0, 1)
    return yaw.astype("f"), pitch.astype("f"), rotation.astype("f")


def _quintic() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build constant linear maps from boundary values to samples and derivatives."""

    # Columns of the identity are the monomials 1, t, ..., t^5.
    def basis(t: np.ndarray, order: int) -> np.ndarray:
        coef = np.polynomial.polynomial.polyder(np.eye(6), order)
        return np.vander(t, N=len(coef), increasing=True) @ coef

    ends = np.array([0.0, DURATION])
    constraints = np.stack([basis(ends, i) for i in range(3)], axis=1).reshape(6, 6)
    inverse = np.linalg.inv(constraints)
    times = np.linspace(DURATION / SAMPLES, DURATION, SAMPLES)
    points = basis(times, 0) @ inverse

    # The square of a quintic's acceleration has degree 6, jerk squared degree 4.
    # Four-point Gauss-Legendre is exact through degree 7 and yields sums of
    # squares even in float32, avoiding cancellation in the expanded Hessians.
    nodes, weights = np.polynomial.legendre.leggauss(4)
    nodes = (nodes + 1) * DURATION / 2
    scale = np.sqrt(weights[:, None] * DURATION / 2)
    jerk = scale * (basis(nodes, 3) @ inverse)
    accel = scale * (basis(nodes, 2) @ inverse)
    return inverse.astype("f"), points.astype("f"), jerk.astype("f"), accel.astype("f")


_YAW, _PITCH, _R_BP = _lattice()
_COEFFICIENTS, _POINTS, _JERK, _ACCEL = _quintic()


def _norm(v: Array) -> Array:
    """Match Torch's zero subgradient at the origin."""
    squared = jnp.sum(jnp.square(v), axis=-1)
    zero = squared == 0
    return jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, squared)))


def _direction(yaw: Array, pitch: Array) -> Array:
    c = jnp.cos(pitch)
    return jnp.stack([c * jnp.cos(yaw), c * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)


def sample_obs(key: Array, rot: Array) -> Array:
    """Sample unnormalised B x 9 body observations as in YOPODataset.__getitem__.

    Draw speed, acceleration and goal in the yaw-aligned *level* frame. Rotate
    them into the same tilted frame used by the depth camera. Rejection is
    independent across samples and between velocity and acceleration.
    """
    batch = rot.shape[0]
    state_key, angle_key, length_key = jax.random.split(key, 3)

    def draw(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        key, old, valid = carry
        key, subkey = jax.random.split(key)
        z = jax.random.normal(subkey, (batch, 2, 3))
        vx = 1.2 - 0.6 * jnp.exp(jnp.log(2.0) * z[:, 0, 0])
        vel = jnp.stack([vx, 0.45 * z[:, 0, 1], 0.3 * z[:, 0, 2]], axis=-1)
        acc = z[:, 1] * jnp.array([0.5, 0.5, 0.3])
        values = jnp.where(valid[..., None], old, jnp.stack([vel, acc], axis=1))
        accepted = jnp.sum(jnp.square(values), axis=-1) < 1.2**2
        return key, values, accepted.at[:, 0].set(accepted[:, 0] & (values[:, 0, 0] >= 0))

    init = state_key, jnp.zeros((batch, 2, 3)), jnp.zeros((batch, 2), bool)
    _, va, _ = jax.lax.while_loop(lambda carry: ~jnp.all(carry[2]), draw, init)
    va = va * jnp.array([SPEED, ACCEL])[None, :, None]
    yaw, pitch = jax.random.normal(angle_key, (2, batch))
    direction = _direction(jnp.deg2rad(yaw * 20), jnp.deg2rad(pitch * 10))
    length = GOAL_LENGTH * jnp.minimum(1.0, 10 * jax.random.uniform(length_key, (batch, 1)))
    level = jnp.concatenate([va, (length * direction)[:, None]], axis=1)

    # For row vectors, world = level @ Rz(yaw).T and body = world @ rot.
    heading = jnp.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    c, s = jnp.cos(heading)[:, None], jnp.sin(heading)[:, None]
    x, y, z = level[..., 0], level[..., 1], level[..., 2]
    world = jnp.stack([c * x - s * y, s * x + c * y, z], axis=-1)
    return jnp.matmul(world, rot, precision="highest").reshape(batch, 9)


def prepare_input(obs_b: Array) -> Array:
    """Normalise [velocity, acceleration, relative goal] and rotate to B x 3 x 5 x 9."""
    vel, acc, goal = jnp.split(obs_b, 3, axis=-1)
    goal = goal / jnp.maximum(_norm(goal), GOAL_LENGTH)[:, None]
    obs = jnp.stack([vel / SPEED, acc / ACCEL, goal], axis=1)
    inputs = jnp.matmul(obs[:, None], _R_BP, precision="highest")
    return inputs.reshape(obs_b.shape[0], 3, 5, 9)


def _relative_endpoints(output: Array, rot: Array) -> tuple[Array, Array]:
    p = output.reshape(output.shape[0], NUM_PRIMITIVES, 10)
    yaw = _YAW + p[..., 0] * (jnp.pi / 12)
    pitch = _PITCH + p[..., 1] * (jnp.pi / 12)
    offsets = _direction(yaw, pitch) * ((1 + p[..., 2:3]) * RANGE)
    va = jnp.stack([p[..., 3:6] * SPEED, p[..., 6:9] * ACCEL], axis=-2)
    va_body = jnp.matmul(va, _R_BP.transpose(0, 2, 1), precision="highest")
    body = jnp.concatenate([offsets[:, :, None], va_body], axis=-2)
    return jnp.matmul(body, rot[:, None].swapaxes(-1, -2), precision="highest"), p[..., 9]


def decode(output: Array, pos: Array, rot: Array) -> tuple[Array, Array]:
    """Return world-frame endpoint states [B,15,3,3] and costs [B,15]."""
    end, scores = _relative_endpoints(output, rot)
    return end.at[:, :, 0].add(pos[:, None]), scores


def best(output: Array, pos: Array, rot: Array) -> Array:
    """Select the absolute endpoint with the lowest *predicted* cost."""
    end, scores = decode(output, pos, rot)
    return end[jnp.arange(output.shape[0]), jnp.argmin(scores, axis=1)]


def interpolate(start: Array, end: Array, t: Array | float) -> Array:
    """Evaluate the quintic joining two (...,3,3) states at scalar time t in seconds."""
    # Solve in coordinates relative to the start, including at large world offsets.
    origin = jnp.zeros_like(start).at[..., 0, :].set(start[..., 0, :])
    boundary = jnp.concatenate([start - origin, end - origin], axis=-2)
    basis = jnp.array(
        [
            [1, t, t**2, t**3, t**4, t**5],
            [0, 1, 2 * t, 3 * t**2, 4 * t**3, 5 * t**4],
            [0, 0, 2, 6 * t, 12 * t**2, 20 * t**3],
        ]
    )
    weights = jnp.matmul(basis, _COEFFICIENTS, precision="highest")
    return origin + jnp.matmul(weights, boundary, precision="highest")


def calculate_yaw(vel: Array, goal_delta: Array, last_yaw: Array, dt: float) -> tuple[Array, Array]:
    """Compute YOPO's velocity/goal yaw blend with a π/2 rad/s rate limit."""

    def wrap(angle: Array) -> Array:
        return (angle + jnp.pi) % (2 * jnp.pi) - jnp.pi

    distance = _norm(goal_delta)
    goal = goal_delta / (distance[..., None] + 1e-5)
    goal_yaw = jnp.arctan2(goal[..., 1], goal[..., 0])
    weight = 6 * jnp.abs(wrap(goal_yaw - last_yaw)) / jnp.pi
    direction = vel / (_norm(vel)[..., None] + 1e-5) + weight[..., None] * goal
    desired = jnp.where(distance > 0.5, jnp.arctan2(direction[..., 1], direction[..., 0]), last_yaw)
    limit = 0.5 * jnp.pi * dt
    delta = jnp.clip(wrap(desired - last_yaw), -limit, limit)
    return wrap(last_yaw + delta), delta / dt


def _smooth_l1(error: Array) -> Array:
    return jnp.where(jnp.abs(error) < 1, 0.5 * jnp.square(error), jnp.abs(error) - 0.5)


def loss(
    output: Array,
    pos: Array,
    rot: Array,
    obs_b: Array,
    distance_fn: Callable[[Array], Array],
    perp_weight: float = 0.5,
    accel_weight: float = 1.0,
    selection_metrics: bool = False,
) -> tuple[Array, dict[str, Array]]:
    """Evaluate the YOPO-Simple objective, including all 15 candidates per example.

    distance_fn queries world points [B,450,3] and returns signed distances
    [B,450] in metres. The caller binds the per-example map IDs. The score head
    regresses the detached trajectory cost. The default perpendicular weight is
    the value in guidance_loss.py, whose comment also describes a 0.0 variant.
    """
    batch = output.shape[0]
    world = jnp.matmul(obs_b.reshape(batch, 3, 3), rot.swapaxes(1, 2), precision="highest")
    end, scores = _relative_endpoints(output, rot)
    start = world.at[:, 2].set(0)[:, [2, 0, 1]]
    boundary = jnp.concatenate([jnp.broadcast_to(start[:, None], end.shape), end], axis=-2)

    def integral(matrix: np.ndarray) -> Array:
        weighted = jnp.matmul(matrix, boundary, precision="highest")
        return jnp.sum(jnp.square(weighted), axis=(-2, -1))

    smooth = 10.0 / SPEED**5 * integral(_JERK)
    accel = accel_weight / SPEED**3 * integral(_ACCEL)
    offsets = jnp.matmul(_POINTS, boundary, precision="highest")
    points = offsets.reshape(batch, NUM_PRIMITIVES * SAMPLES, 3) + pos[:, None]
    distance = distance_fn(points).reshape(batch, NUM_PRIMITIVES, SAMPLES)
    safety = jnp.mean(jnp.exp((D0 - distance) / DECAY), axis=-1)

    target = world[:, 2]
    length = _norm(target)
    direction = target / (length[:, None] + 1e-8)
    along = jnp.sum(end[:, :, 0] * direction[:, None], axis=-1)
    perp = _norm(end[:, :, 0] - along[..., None] * direction[:, None])
    goal = 0.15 * (_smooth_l1(length[:, None] - along) + perp_weight * perp)

    cost = smooth + safety + goal + accel
    trajectory = jnp.mean(cost)
    score = jnp.mean(_smooth_l1(scores - jax.lax.stop_gradient(cost)))
    metrics = {
        "trajectory": trajectory,
        "score": score,
        "smooth": jnp.mean(smooth),
        "safety": jnp.mean(safety),
        "goal": jnp.mean(goal),
        "accel": jnp.mean(accel),
    }
    if selection_metrics:
        # Inference sees only scores. Use the ESDF afterwards to audit its choice.
        chosen = jnp.argmin(scores, axis=1)
        ids = jnp.arange(batch)
        selected = cost[ids, chosen]
        metrics.update(
            selected_cost=selected.mean(),
            selected_safety=safety[ids, chosen].mean(),
            cost_above_minimum=(selected - cost.min(axis=1)).mean(),
            minimum_cost_match=(chosen == jnp.argmin(cost, axis=1)).mean(),
        )
    return trajectory + score, metrics
