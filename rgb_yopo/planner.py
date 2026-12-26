"""Polar lattice, exact minimum-jerk interpolation and GeoMonoPlan losses.

Coordinates follow dani-yopo: image order, forward/left/up, row vectors.
Time is expressed in base seconds; only the physical IO is speed-scaled.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .world import clearance

SPEED = 3.0
ACCEL = 3.0
RANGE = 2.5
DURATION = 2 * RANGE / SPEED
COUNT, TOP_K = 15, 8
SAMPLES = 30
MARGIN, DECAY = 0.34, 0.20
# Half-length version of the public 6 m/s, 10 m span, 10/6**5 jerk weight.
JERK_WEIGHT = 4 * 10 / 6**5
GOAL_WEIGHT = 0.30


def lattice():
    yaw, pitch = np.meshgrid(np.arange(2, -3, -1) * 18.0, np.arange(1, -2, -1) * 20.0)
    yaw, pitch = np.deg2rad(yaw.ravel()), np.deg2rad(pitch.ravel())
    c, s, u, v = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    mat = np.array([[c * u, -s, -c * v], [s * u, c, -s * v], [v, np.zeros_like(u), u]])
    return yaw.astype("f"), pitch.astype("f"), mat.transpose(2, 0, 1).astype("f")


YAW, PITCH, ROTATION = lattice()


def basis(times, derivative):
    coefficients = np.polynomial.polynomial.polyder(np.eye(6), derivative)
    return np.vander(times, len(coefficients), increasing=True) @ coefficients


_INVERSE = np.linalg.inv(
    np.stack([basis([0, DURATION], i) for i in range(3)], axis=1).reshape(6, 6)
)


def weights(times):
    """Map boundary p,v,a to the corresponding values at each time in seconds."""
    return (np.stack([basis(times, i) for i in range(3)], axis=1) @ _INVERSE).astype("f")


def _jerk():
    # Three Gauss-Legendre nodes integrate the degree-4 squared jerk exactly.
    t, w = np.polynomial.legendre.leggauss(3)
    return (
        np.sqrt(w[:, None] * DURATION / 2) * (basis((1 + t) * DURATION / 2, 3) @ _INVERSE)
    ).astype("f")


JERK = _jerk()
POINTS = weights(np.linspace(0, DURATION, SAMPLES + 1)[1:])[:, 0]
PATH = weights(np.linspace(0, DURATION, 16))[:, 0]


def norm(x):
    return jnp.sqrt(jnp.maximum(jnp.sum(x**2, -1), 1e-12))


def normalize(obs):
    """[B,3,3] base-speed velocity, acceleration and goal -> [B,9]."""
    v, a, g = obs[:, 0], obs[:, 1], obs[:, 2]
    return jnp.concatenate((v / SPEED, a / ACCEL, g / jnp.maximum(2 * RANGE, norm(g)[:, None])), -1)


def boundary(pred, obs):
    """Decode [B,15,11] raw predictions to [B,15,6,3] relative boundary states."""
    p = jnp.tanh(pred[..., :9])
    yaw = YAW + p[..., 0] * (jnp.pi / 12)
    pitch = PITCH + p[..., 1] * (jnp.pi / 12)
    r = (1 + p[..., 2]) * RANGE
    xy = jnp.cos(pitch) * r
    offset = jnp.stack((xy * jnp.cos(yaw), xy * jnp.sin(yaw), r * jnp.sin(pitch)), -1)
    va = jnp.stack((p[..., 3:6] * SPEED, p[..., 6:9] * ACCEL), -2) @ ROTATION.mT
    start = jnp.concatenate((jnp.zeros_like(obs[:, :1]), obs[:, :2]), axis=1)
    return jnp.concatenate(
        (jnp.broadcast_to(start[:, None], va.shape[:2] + (3, 3)), offset[..., None, :], va), -2
    )


def analytic(curve, goal):
    smooth = JERK_WEIGHT * jnp.sum((JERK @ curve) ** 2, (-1, -2))
    length = norm(goal)[:, None]
    direction = (goal / length)[:, None]
    dp = curve[:, :, 3]
    along = jnp.sum(dp * direction, -1)
    perpendicular = norm(dp - along[..., None] * direction)
    guidance = GOAL_WEIGHT * (optax.huber_loss(along - length) + 0.5 * perpendicular)
    return smooth, guidance


def shortlist(logits, cost):
    ids = jax.lax.top_k(logits, TOP_K)[1]
    rank = jnp.take_along_axis(cost, ids, -1).argmin(-1)
    return ids[jnp.arange(len(ids)), rank]


def choose(pred, obs):
    """Deployment. There is no distance oracle in this call."""
    curve = boundary(pred, obs)
    jerk, goal = analytic(curve, obs[:, 2])
    cost = jerk + goal + jax.nn.softplus(pred[..., 10])
    return curve, cost, shortlist(pred[..., 9], cost)


def objective(pred, obs, boxes, pos, rot, progress=1.0):
    """Supervise endpoints, collision-free top-K logits and detached collision costs."""
    curve, estimated, choice = choose(pred, obs)
    smooth, goal = analytic(curve, obs[:, 2])
    xyz = (POINTS @ curve) @ rot[:, None].mT + pos[:, None, None]
    distance = jax.vmap(clearance)(boxes, xyz)
    collision = jnp.exp((MARGIN - distance) / DECAY).mean(-1)
    # Upweight progress for endpoint supervision only. Keep the deployed cost fixed.
    total = smooth + progress * goal + collision
    safe = distance.min(-1) > 0
    positive = jax.lax.top_k(jnp.where(safe, -total, -jnp.inf), TOP_K)[1]
    labels = jnp.sum(jax.nn.one_hot(positive, COUNT), 1) * safe
    selection = optax.sigmoid_binary_cross_entropy(pred[..., 9], labels).mean()
    risk = optax.huber_loss(jax.nn.softplus(pred[..., 10]), jax.lax.stop_gradient(collision)).mean()
    ids = jnp.arange(len(obs)), choice
    metrics = dict(
        jerk=smooth.mean(),
        goal=goal.mean(),
        collision=collision.mean(),
        selection=selection,
        risk=risk,
        chosen_cost=total[ids].mean(),
        safe=safe[ids].mean(),
        cost_error=jnp.abs(estimated[ids] - (smooth + goal + collision)[ids]).mean(),
    )
    return total.mean() + selection + risk, metrics
