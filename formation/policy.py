"""Shared categorical policy over lateral and vertical intercept targets."""

import jax
import jax.numpy as jnp

from . import task

CRUISE = 2.48
# Local displacements from each agent's lane. No motion primitive changes the simulated pose.
ACTIONS = (
    (0.0, 0.0),
    (-0.18, 0.0),
    (0.18, 0.0),
    (-0.33, 0.0),
    (0.33, 0.0),
    (-0.52, 0.0),
    (0.52, 0.0),
    (-0.76, 0.0),
    (0.76, 0.0),
    (0.0, 0.42),
    (0.0, -0.42),
)
K = len(ACTIONS)
INPUT = 19
VALUE = 28


def init(key, widths, scale):
    """Initialize a dense stack with a small final layer and zero biases."""
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        gain = scale if i == len(widths) - 2 else 1.0
        w = jax.random.normal(jax.random.fold_in(key, i), (a, b)) * gain / a**0.5
        layers.append((w, jnp.zeros(b)))
    return tuple(layers)


def networks(seed):
    """Build a shared actor and central critic from independent keys."""
    return init(jax.random.key(seed), [INPUT, 16, 16, 1], 0.015), init(
        jax.random.key(seed + 1), [VALUE, 48, 48, 1], 0.1
    )


def net(weights, x):
    """Apply the scalar network along the final axis of any batch."""
    for w, b in weights[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = weights[-1]
    return (x @ w + b)[..., 0]


def logits(weights, features):
    # Symmetric preference for smaller commands, with no obstacle-specific prior.
    """Combine learned candidate scores with the fixed motion preference."""
    return 2.5 * net(weights, features) - 2.0 * features[..., 0] - 1.2 * features[..., 1]


def command(p, target, action, speed=CRUISE):
    """Turn a discrete per-vehicle choice into a tracking reference."""
    return reference(p, target, jnp.asarray(ACTIONS)[action], speed)


def reference(p, target, delta, speed=CRUISE):
    """Synchronize progress and add the selected displacements to fixed slots."""
    yerror = p[..., 1] - target[..., 1]
    vy = speed - 0.85 * (yerror - yerror.mean(1, keepdims=True))
    return jnp.stack(
        [target[..., 0] + delta[..., 0], jnp.clip(vy, 1.65, 3.15), 1.5 + delta[..., 1]], -1
    )


def stencil(p, columns):
    """Nine 10 cm offsets from the upstream swarm_rl observation."""
    grid = jnp.array([[i * 0.1, j * 0.1] for i in range(-1, 2) for j in range(-1, 2)])
    rel = columns[:, None] - p[:, :, None, :2]
    d = jnp.linalg.norm(rel[:, :, :, None] - grid, axis=-1)
    return d.min(axis=-2)


def projection(p, v, tilt, goal, t):
    """Kinematic clearance feature only. No gradients or state transitions use this model."""
    f = jnp.clip((t - 0.06) / 0.8, 0.0, 1.0)
    a = f * f * (3 - 2 * f)
    coast = jnp.clip(t, 0.0, 0.38)
    inertial = p + coast * v + 0.28 * coast * coast * tilt
    return (1.0 - a) * inertial + a * goal


def column_risk(p, v, tilt, scene, tx, sensor):
    """Estimate candidate clearances and urgency using only the chosen sensor."""
    if sensor == "stencil":
        d = stencil(p, scene.columns)
        rx = (d[..., 1] ** 2 - d[..., 7] ** 2) / 0.4
        ry = (d[..., 3] ** 2 - d[..., 5] ** 2) / 0.4
        points = (p[..., :2] + jnp.stack([rx, ry], -1))[:, :, None]
    else:
        points = scene.columns[:, None]
    dy = points[..., 1] - p[:, :, None, 1]
    t = (dy + 0.2 * jnp.maximum(CRUISE - v[..., 1, None], 0.0)) / CRUISE
    x = projection(
        p[..., 0, None, None],
        v[..., 0, None, None],
        tilt[..., None, None],
        tx[..., None],
        t[:, :, None, :],
    )
    margin = jnp.abs(points[:, :, None, :, 0] - x)
    visible = (dy > -0.06) & (dy < 5.0) & (jnp.abs(points[..., 0] - p[:, :, None, 0]) < 2.5)
    weight = jnp.clip(2.0 - t, 0.0, 1.0) * visible
    dist = jnp.where(visible[:, :, None, :], margin, 10.0)
    band = jnp.clip((0.65 - dist) * 2.0, 0.0, 1.0)
    far = (weight[:, :, None, :] * band).max(-1)
    close = (jnp.clip((0.36 - dist) * 5.0, 0.0, 1.0) * weight[:, :, None, :]).max(-1)
    urgency = (band * jnp.clip(1.7 - t[:, :, None, :], 0.0, 1.0)).max(-1)
    return far, close, urgency


def ball_risk(p, v, tilt, ball, tx, tz):
    # An approaching projectile is extrapolated from its measured position and velocity.
    """Estimate closest approach around each visible descending interception."""
    obj = ball.pos[:, None, None]
    speed = ball.vel[:, None, None]
    dz = obj[..., 2] - tz[..., None]
    root = speed[..., 2] ** 2 + 2 * task.GRAVITY * dz
    t = (speed[..., 2] + task.root_of_squares(jnp.maximum(0.0, root))) / task.GRAVITY
    seen = ball.launched[:, None, :] & (ball.pos[..., 2][:, None, :] >= 0.2)
    seen = seen & (jnp.linalg.norm(ball.pos[:, None] - p[:, :, None], axis=-1) <= 10.0)
    active = (root >= 0) & (t >= 0.0) & seen[:, :, None]
    x = projection(
        p[..., 0, None, None], v[..., 0, None, None], tilt[..., None, None], tx[..., None], t
    )
    y = p[..., 1, None, None] + v[..., 1, None, None] * t
    dx = obj[..., 0] + speed[..., 0] * t - x
    dy = obj[..., 1] + speed[..., 1] * t - y
    vx = speed[..., 0] - v[..., 0, None, None]
    vy = speed[..., 1] - v[..., 1, None, None]
    vz = speed[..., 2] - task.GRAVITY * t
    d2 = dx**2 + dy**2 - (dx * vx + dy * vy) ** 2 / (vx**2 + vy**2 + vz**2 + 1e-6)
    dist = jnp.where(active, task.root_of_squares(jnp.maximum(0.0, d2)), 10.0)
    band = jnp.clip((0.7 - dist) * 2.0, 0.0, 1.0)
    return (
        band.max(-1),
        jnp.clip((0.38 - dist) * 5.0, 0.0, 1.0).max(-1),
        (band * jnp.clip(1.8 - t, 0.0, 1.0)).max(-1),
    )


def observe(state, previous, ball, target, scene, t, sensor):
    """Build per-candidate features and pooled critic statistics."""
    p, v = state.pos, state.vel
    qx, qy, qz, qw = jnp.moveaxis(state.quat, -1, 0)
    tilt = 19.62 * (qw * qy + qx * qz)
    delta = jnp.asarray(ACTIONS)
    tx = target[None, :, 0, None] + delta[:, 0]
    tz = target[None, :, 2, None] + delta[:, 1]
    c, c1, c2 = column_risk(p, v, tilt, scene, tx, sensor)
    b, b1, b2 = ball_risk(p, v, tilt, ball, tx, tz)
    old = delta[previous]
    step = jnp.linalg.norm(delta - old[:, :, None], axis=-1)
    dx = tx - p[..., 0, None]
    dz = tz - p[..., 2, None]
    dev = p - target
    offset = dev - dev.mean(1, keepdims=True)
    vx = v[..., 0]
    raw = [
        jnp.linalg.norm(delta, axis=-1),
        step,
        c,
        c1,
        c2,
        b,
        b1,
        b2,
        jnp.abs(dx),
        jnp.abs(dz),
        jnp.abs(delta[:, 1]),
        jnp.abs(dx - 0.3 * vx[..., None]),
        dx * vx[..., None],
        jnp.abs(delta[:, 0] - dev[..., 0].mean(1, keepdims=True)[:, :, None]),
        c.max(-1, keepdims=True),
        b.max(-1, keepdims=True),
        jnp.abs(tilt[..., None]) * 0.25,
        jnp.abs(offset[..., 0, None]),
        jnp.abs(delta[:, 0]),
    ]
    features = jnp.stack(jnp.broadcast_arrays(*raw), -1)
    stats = jnp.stack(
        [
            c[..., 0],
            c.min(-1),
            c1[..., 0],
            c2[..., 0],
            b[..., 0],
            b.min(-1),
            b1[..., 0],
            b2[..., 0],
            jnp.abs(vx),
            jnp.abs(offset[..., 0]),
            jnp.abs(offset[..., 1]),
            jnp.abs(dev[..., 2]),
            jnp.linalg.norm(old, axis=-1),
            jnp.broadcast_to(t / task.STEPS, vx.shape),
        ],
        -1,
    )
    pooled = jnp.broadcast_to(stats.max(1, keepdims=True), stats.shape)
    return features, jnp.concatenate((stats, pooled), -1)
