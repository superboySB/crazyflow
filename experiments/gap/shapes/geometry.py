"""Convex slit geometry and differentiable LED rendering for the Crazyflow gap task."""

import math

import jax
import jax.numpy as jnp
from jax import Array

from zuanfeng import physics, task, vision

SHAPES = ("rectangle", "hexagon", "octagon", "trapezoid", "ellipse", "stadium")
# Counterclockwise in gate (wide, narrow) coordinates. Each axis spans [-1, 1].
_PROFILES = (
    ((-1, -1), (1, -1), (1, 1), (-1, 1)),
    ((-0.5, -1), (0.5, -1), (1, 0), (0.5, 1), (-0.5, 1), (-1, 0)),
    (
        (-0.72, -1),
        (0.72, -1),
        (1, -0.35),
        (1, 0.35),
        (0.72, 1),
        (-0.72, 1),
        (-1, 0.35),
        (-1, -0.35),
    ),
    ((-1, -1), (1, -1), (0.7, 1), (-0.7, 1)),
    tuple((math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)) for i in range(16)),
)
_ARCS = tuple((math.cos(i * math.pi / 4), math.sin(i * math.pi / 4)) for i in range(-2, 3))


def vertices(half: Array, shape: int) -> Array:
    """Inner opening corners in metres, shape (..., edge_count, 2). Shape is static."""
    if not 0 <= shape < len(SHAPES):
        raise ValueError(f"Invalid shape index {shape}")
    half = jnp.asarray(half)
    if shape == 5:
        # Semicircle radius equals the narrow half-height in physical metres.
        a, b = half[..., 0], half[..., 1]
        center = jnp.stack([a - b, jnp.zeros_like(b)], -1)
        cap = center[..., None, :] + b[..., None, None] * jnp.array(_ARCS)
        return jnp.concatenate([cap, -cap], axis=-2)
    return half[..., None, :] * jnp.asarray(_PROFILES[shape])


def normals(corners: Array) -> Array:
    """Outward unit normals of each edge from vertex i to i+1."""
    edge = jnp.roll(corners, -1, axis=-2) - corners
    outward = jnp.stack([edge[..., 1], -edge[..., 0]], -1)
    return outward / jnp.linalg.norm(outward, axis=-1, keepdims=True)


def led_centers(corners: Array) -> Array:
    """Intersect the two incident edges after expanding both by half the LED width."""
    current = normals(corners)
    previous = jnp.roll(current, 1, axis=-2)
    scale = (0.5 * vision.LED_WIDTH) / (1 + (current * previous).sum(-1, keepdims=True))
    return corners + (current + previous) * scale


def render(
    pos: Array, rotation: Array, roll: Array, half: Array, key: Array | None, shape: int
) -> Array:
    """Return 60x80 linear RGB from the branch camera for one static profile."""
    if shape == 0:
        return vision.render(pos, rotation, roll, half, key)
    return render_led(pos, rotation, roll, led_centers(vertices(half, shape)), key)


def render_led(
    pos: Array,
    rotation: Array,
    roll: Array,
    points: Array,
    key: Array | None,
    active: Array | None = None,
) -> Array:
    """Common pinhole camera. A padded outline repeats its first point at the end."""
    # Keep the pinhole, exposure and anti-aliasing conventions of vision.render.
    f = vision.FOCAL * vision.TRAIN_WIDTH / vision.WIDTH
    y, z = vision._plane(vision.TRAIN_HEIGHT, vision.TRAIN_WIDTH)
    origin = pos + vision.OFFSET * rotation[:, :, 0]
    c, s = jnp.cos(roll)[..., None], jnp.sin(roll)[..., None]
    u, v = points[..., 0], points[..., 1]
    world = jnp.stack([jnp.zeros_like(u), c * u - s * v, s * u + c * v], axis=-1)
    ray = (world - origin[:, None, :]) @ rotation
    depth = jnp.maximum(ray[..., 0], 0.04)
    uv = f * ray[..., 1:] / depth[..., None]
    blur = 0.59

    def bar(a: Array, b: Array, d: Array) -> Array:
        dy, dz = (b - a)[:, 0, None, None], (b - a)[:, 1, None, None]
        length = jnp.sqrt(dy * dy + dz * dz + 1e-6)
        cy, cz = y * f - a[:, 0, None, None], z * f - a[:, 1, None, None]
        dist = (dy * cz - dz * cy) / length
        along = (dy * cy + dz * cz) / length
        thickness = f * vision.LED_WIDTH / d[:, None, None]
        sigma = jnp.sqrt(blur**2 + thickness**2 / 12)
        extent = jax.nn.sigmoid(1.8 * along / blur) - jax.nn.sigmoid(1.8 * (along - length) / blur)
        return extent * jnp.exp(-0.5 * (dist / sigma) ** 2)

    edges = jax.vmap(bar, in_axes=(1, 1, 1))(uv, jnp.roll(uv, -1, axis=1), depth)
    if active is not None:
        edges = jnp.where(active.T[..., None, None], edges, 0.0)
    glow = jnp.where(origin[:, 0, None, None] < 0, edges.sum(0), 0.0)
    color = jnp.array(vision.LED_RGB)
    if key is not None:
        color = color * jax.random.uniform(key, (len(pos), 1, 1, 1), minval=0.92, maxval=1.07)
    return jnp.clip(glow[..., None] * color, 0.0, 1.0)


def geometry(x: Array, roll: Array, half: Array, shape: int) -> tuple[Array, Array]:
    """Return overlap and minimum signed support clearance for (..., batch, 17)."""
    if shape == 0:
        return task.geometry(x, roll, half)
    basis = task.frame(roll)
    local = (basis @ x[..., :3, None])[..., 0]
    body = basis @ physics.rotation(x)
    overlap = jnp.abs(local[..., 0]) <= task.WALL_HALF + jnp.abs(body[..., 0, :]) @ task.BOX
    corners = vertices(half, shape)
    n = normals(corners)
    # Each half-space must contain the full oriented box, including pitch and yaw.
    allowance = (n * (corners - local[..., None, 1:])).sum(-1)
    support = jnp.abs(n @ body[..., 1:, :]) @ task.BOX
    return overlap, jnp.min(allowance - support, axis=-1)


def assess(ticks: Array, s: task.Scene, shape: int) -> dict[str, Array]:
    """Use task.assess at 150 Hz, replacing only the opening's signed margin."""
    if shape == 0:
        return task.assess(ticks, s)
    states = ticks.reshape((-1,) + ticks.shape[-2:])
    overlap, margin = geometry(states, s.roll, s.half, shape)
    hit = overlap & (margin <= 0)
    collision = hit.any(0)
    grounded = (
        states[..., 2] <= -1.5 + jnp.abs(physics.rotation(states)[..., 2, :]) @ task.BOX
    ).any(0)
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
        event_frame=jnp.where(overlap.any(0), 1 + event // physics.TICKS, -1),
    )
