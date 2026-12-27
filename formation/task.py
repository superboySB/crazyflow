"""FormationUnified geometry, ballistics and four reward channels, batched over worlds."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

DT = 0.02
STEPS = 900
PER_ACTION = 10
H = STEPS // PER_ACTION
GRAVITY = 9.81
RADIUS = 0.15
WEIGHTS = (0.14240923087088264, 0.2187620445033934, 0.1264834494007547, 0.5123452752249692)
SHAPES = {
    "triangle": ((1.0, 0.0), (-0.5, 0.866), (-0.5, -0.866)),
    "square": ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)),
    "tetragon": ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0), (0.0, 0.0)),
    "hexagon": (
        (0.0, 0.0),
        (1.7321, -1.0),
        (0.0, -2.0),
        (-1.7321, -1.0),
        (-1.7321, 1.0),
        (0.0, 2.0),
        (1.7321, 1.0),
    ),
}


def slots(shape):
    """Return the labeled target coordinates in metres, including hover altitude."""
    p = jnp.asarray(SHAPES[shape])
    return jnp.concatenate((p, jnp.full((len(p), 1), 1.5)), axis=-1)


class Scene(NamedTuple):
    """Per-world reset, physical variations and pre-sampled obstacle parameters."""

    initial: jax.Array
    rpy: jax.Array
    variation: jax.Array
    wind: jax.Array
    columns: jax.Array
    count: jax.Array
    throws: jax.Array
    flight: jax.Array
    heights: jax.Array
    picks: jax.Array
    velocity: jax.Array


class Ball(NamedTuple):
    """Ball position, velocity and persistent launch flags for both projectiles."""

    pos: jax.Array
    vel: jax.Array
    launched: jax.Array


def grid_positions(idx):
    """Convert flattened grid indices to the staggered XY coordinates."""
    row, col = idx // 8, idx % 8
    x = 2 - 0.5 * col - 0.25 * ((row % 2) == 0)
    return jnp.stack([x, 2 + 0.5 * row], -1)


def scenes(key, n, shape="triangle", columns=10, balls=2, strength=0.0, speed=1.0):
    """Generate independent seeded worlds with fixed-size obstacle buffers."""
    keys = jax.random.split(key, 11)
    target = slots(shape)

    def noise(i, s):
        return (
            jax.random.uniform(keys[i], (n, len(target), 3), minval=-1, maxval=1)
            * jnp.asarray(s)
            * strength
        )

    init = target + noise(0, [0.045, 0.045, 0.045])
    # 8 columns across x 64 rows, 0.5 m spacing, staggered cells; no replacement.
    ranks = jax.random.randint(keys[4], (n, 512), 0, 512)
    _, idx = jax.lax.top_k(ranks, 16)
    points = grid_positions(idx)
    points = jnp.where(jnp.arange(16)[None, :, None] < columns, points, -100.0)
    # Pattern 1. Speeds drawn independently per world and ball.
    t = jnp.ceil(jax.random.uniform(keys[5], (n, 2), minval=150.0, maxval=600.0)).astype(jnp.int32)
    t = jnp.where(jnp.arange(2)[None, :] < balls, t, STEPS + 1)
    duration = jax.random.uniform(keys[6], (n, 2), minval=0.8, maxval=1.6)
    height = jax.random.uniform(keys[7], (n, 2), minval=0.5, maxval=1.5)
    picks = jax.random.uniform(keys[8], (n, 2, 2))
    direction = jax.random.uniform(keys[9], (n, 2, 2), minval=-1.0, maxval=1.0)
    velocity = jax.random.uniform(keys[10], (n, 2, 1), minval=2.0, maxval=5.0) * speed
    velocity = (
        direction * velocity / jnp.maximum(jnp.linalg.norm(direction, axis=-1, keepdims=True), 1e-8)
    )
    return Scene(
        init,
        noise(1, [0.05, 0.05, 0.07]),
        1 + noise(2, [0.025, 0.025, 0.08]),
        noise(3, 0.20),
        points,
        jnp.asarray(columns),
        t,
        duration,
        height,
        picks,
        velocity,
    )


def idle(scene):
    """Place two stationary, unseen balls at the ground before launch."""
    p = jnp.broadcast_to(
        jnp.array([[0.0, 0.0, 0.15], [1.0, 0.0, 0.15]]), (len(scene.initial), 2, 3)
    )
    return Ball(p, jnp.zeros_like(p), jnp.zeros(p.shape[:2], bool))


def launch(scene, pos, vel):
    """Solve for launch states using the live team centroid and bounding box."""
    xy = pos[:, :, :2]
    low = jnp.min(xy, axis=1, keepdims=True)
    high = jnp.max(xy, axis=1, keepdims=True)
    delta = jnp.mean(vel[:, :, :2], axis=1, keepdims=True) - scene.velocity
    start = low + scene.picks * (high - low) + delta * scene.flight[..., None]
    z = pos[..., 2].mean(-1, keepdims=True)
    height = z * scene.heights
    vz = (z - height) / scene.flight + 0.5 * GRAVITY * scene.flight
    return jnp.concatenate((start, height[..., None]), -1), jnp.concatenate(
        (scene.velocity, vz[..., None]), -1
    )


def tick_ball(scene, obj, pos, vel, t):
    """Fire before a task step, integrate ballistic motion and clamp at the floor."""
    fire = (scene.throws == t)[..., None]
    start, velocity = launch(scene, pos, vel)
    p = jnp.where(fire, start, obj.pos)
    v = jnp.where(fire, velocity, obj.vel)
    a = jnp.array([0.0, 0.0, -GRAVITY])
    p = p + v * DT + 0.5 * a * DT**2
    v = v + a * DT
    landed = (p[..., 2] < RADIUS) & (v[..., 2] < 0)
    p = p.at[..., 2].set(jnp.maximum(RADIUS, p[..., 2]))
    return Ball(p, jnp.where(landed[..., None], 0.0, v), obj.launched | fire[..., 0])


@jax.custom_jvp
def root_of_squares(x):
    """Square root with an explicit derivative at a perfect shape match."""
    return jnp.sqrt(x)


@root_of_squares.defjvp
def root_derivative(primals, tangents):
    """Use the zero subgradient when the squared error is zero."""
    (x,), (dx,) = primals, tangents
    y = root_of_squares(x)
    return y, jnp.where(y > 1e-8, 0.5 * dx / jnp.maximum(y, 1e-8), 0.0)


@jax.custom_jvp
def vector_norm(x):
    """Euclidean norm on the final axis with a safe zero-vector derivative."""
    return jnp.linalg.norm(x, axis=-1)


@vector_norm.defjvp
def norm_derivative(primals, tangents):
    """Avoid division by zero when two positions or commands coincide."""
    (x,), (dx,) = primals, tangents
    y = vector_norm(x)
    return y, jnp.sum(x * dx, -1) / jnp.maximum(1e-8, y)


def pairs(p):
    """Form the symmetric matrix of three-dimensional pair distances."""
    return vector_norm(p[..., None, :, :] - p[..., :, None, :])


def laplacian(dist, normalized):
    """Compute either upstream graph matrix, including its degree broadcast."""
    degree = dist.sum(-1)
    if normalized:
        scale = jax.lax.rsqrt(jnp.maximum(degree, 1e-8))
        return jnp.eye(dist.shape[-1]) - dist * scale[..., None, :] * scale[..., :, None]
    # Preserve upstream broadcasting of D (a vector), not diag(D).
    return degree[..., None, :] - dist


def geometry(p, target):
    """Return both graph errors, diameter residual and smallest inter-agent gap."""
    actual = pairs(p)
    desired = pairs(target)

    def cost(normalize):
        diff = laplacian(actual, normalize) - laplacian(desired, normalize)
        return root_of_squares(jnp.sum(diff**2, axis=(-2, -1)))

    gap = (actual + 100 * jnp.eye(len(target))).min((-2, -1))
    size = actual.max((-2, -1)) - desired.max()
    return cost(True), cost(False), size, gap


class Measurement(NamedTuple):
    """Physical task rewards and event measurements for one simulator frame."""

    terms: jax.Array
    unsafe: jax.Array
    distances: jax.Array
    normalized: jax.Array
    raw: jax.Array
    slot_error: jax.Array
    near: jax.Array
    change: jax.Array


def measure(
    scene,
    ball,
    p,
    v,
    heading,
    yaw_rate,
    effort,
    throttle_diff,
    action_delta,
    target,
    t,
    previous_bad,
    evaluation,
):
    """Each term is per vehicle, as in FormationUnified. Episode flags are shared."""
    n = len(target)
    b = vector_norm(ball.pos[:, None] - p[:, :, None])
    d = vector_norm(scene.columns[:, None] - p[:, :, None, :2])
    norm, raw, size, gap = geometry(p, target)
    rf = (1 / (1 + ((norm - 0.04) * 10 / n) ** 2) - 0.04 * n) * 0.5
    rs = ((1 / (1 + size**2) + 1 / (1 + raw) - 2) / n - 0.04 * n) * 3 + 2.36
    crash = (p[..., 2] < 0.2) | (p[..., 2] > 2.8)
    hits = (b < RADIUS).sum(-1) + (d < RADIUS).sum(-1)
    bc = b.min(-1)
    dc = d.min(-1)
    unsafe = jnp.stack(
        [jnp.any(dc < RADIUS, 1), jnp.any(bc < RADIUS, 1), gap < RADIUS, jnp.any(crash, 1)], -1
    )
    bad = previous_bad | unsafe.any(-1)
    # Evaluation flies the full episode; the upstream flag is true on every intact tick.
    intact = ~bad if evaluation else jnp.broadcast_to(t >= STEPS, bad.shape)
    end = (10.0 * intact - 10.0 * bad)[:, None]
    active = ball.launched & ~((ball.vel[..., 2] < 1e-6) & (ball.pos[..., 2] < 0.5))
    dyn = jnp.where(active.any(1), 0.2, 1.0)
    after = ball.launched.all(-1) & ~active.any(-1)
    form = 5 * rs * (dyn + 0.2 * after) + 5 * rf * dyn - (gap < 0.4) * 1.0 - (gap < RADIUS) * 10.0
    rb = -10.0 * (b < 0.4) + 25 * (jnp.clip(b, 0.4, 0.6) - 0.6) + jnp.maximum(b - 0.6, 0)
    rb = (rb * active[:, None]).min(-1)
    rc = (jnp.clip(d, 0.15, 0.4) - 0.4).sum(-1) / jnp.maximum(1, scene.count)
    obstacle = 10 * rb + rc - 20 * hits
    reach = vector_norm(p - target - jnp.array([0.0, 32.4, 0.0]))
    velocity = jnp.maximum(0.0, 2.0 - vector_norm(v - jnp.array([0.0, 2.0, 0.0])))
    height = jnp.maximum(0.0, 1 - jnp.abs(p[..., 2] - 1.5))
    align = jnp.maximum(0.0, 1.0 - vector_norm(heading - jnp.array([1.0, 0.0, 0.0])))
    forward = (
        (5 * height + 10 * velocity) * dyn[:, None] + 50 * intact[:, None] / (1 + reach) + align
    ) * dyn[:, None]
    smooth = (
        0.5 * jnp.maximum(0.0, 2.5 - effort)
        + jnp.maximum(0.0, 2.5 - action_delta)
        + jnp.maximum(0.0, 1.5 - jnp.abs(yaw_rate))
        + 2 * jnp.maximum(0.0, 0.5 - throttle_diff)
    )
    terms = (
        jnp.stack([jnp.broadcast_to(form[:, None], smooth.shape), obstacle, forward, smooth], -1)
        + end[..., None]
    )
    diff = p - target
    slot = vector_norm(diff - diff.mean(1, keepdims=True))
    nearest = jnp.minimum(bc, dc)
    return Measurement(
        terms,
        unsafe,
        jnp.stack([dc.min(1), bc.min(1), gap], -1),
        norm,
        raw,
        slot,
        nearest,
        throttle_diff,
    )
