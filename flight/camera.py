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


def render_led(
    pos: Array,
    rotation: Array,
    roll: Array,
    points: Array,
    key: Array | None,
    active: Array | None = None,
    disc: Array | None = None,
    to_gate: Array | None = None,
) -> Array:
    """Common pinhole camera. A padded outline repeats its first point at the end."""
    if to_gate is not None:
        pos, rotation = (to_gate @ pos[..., None])[..., 0], to_gate @ rotation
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
    if disc is not None:
        # Ray/plane intersection in the camera's rectified pixel coordinates.
        # A radial Gaussian integrates the LED strip using its local pixel footprint.
        ray_world = (
            rotation[:, None, None, :, 0]
            + y[..., None] * rotation[:, None, None, :, 1]
            + z[..., None] * rotation[:, None, None, :, 2]
        )
        dx = ray_world[..., 0]
        scale = -origin[:, None, None, 0] / jnp.maximum(dx, 0.04)
        offset = (
            origin[:, None, None, 1:]
            + scale[..., None] * ray_world[..., 1:]
            - disc[:, None, None, :2]
        )
        radius = jnp.sqrt(jnp.sum(offset**2, -1) + 1e-12)
        grad = offset / radius[..., None]
        dr = jnp.sum(grad * ray_world[..., 1:], -1) / jnp.maximum(dx, 0.04)
        normal = jnp.concatenate([-dr[..., None], grad], -1)
        pixel = jnp.einsum("bhwi,bij->bhwj", normal, rotation[:, :, 1:])
        footprint2 = (scale / f) ** 2 * (pixel**2).sum(-1)
        variance = blur**2 * footprint2 + vision.LED_WIDTH**2 / 12
        error = radius - disc[:, None, None, 2] - 0.5 * vision.LED_WIDTH
        ring = jnp.where((scale > 0) & (dx > 0), jnp.exp(-0.5 * error**2 / variance), 0.0)
        glow = jnp.where(disc[:, None, None, 2] > 0, ring, glow)
    color = jnp.array(vision.LED_RGB)
    if key is not None:
        color = color * jax.random.uniform(key, (len(pos), 1, 1, 1), minval=0.92, maxval=1.07)
    return jnp.clip(glow[..., None] * color, 0.0, 1.0)


def outlines(half: Array, kinds: Array) -> tuple[Array, Array, Array, Array]:
    """Select each scene's aperture vertices, outward normals, LED centers and edge mask.

    Each row uses its own half-width and half-height in metres. Repeating the first
    vertex closes the polygon and gives all six shapes a common 16-edge layout.
    """
    arrays = []
    for i in range(6):
        v = vertices(half, i)
        n = normals(v)
        led = led_centers(v)
        count = v.shape[1]

        def pad(x: Array) -> Array:
            return jnp.concatenate((x, jnp.repeat(x[:, :1], 16 - count, axis=1)), axis=1)

        arrays.append(
            (pad(v), pad(n), pad(led), jnp.broadcast_to(jnp.arange(16) < count, (len(v), 16)))
        )
    return jax.tree.map(lambda *xs: jnp.stack(xs)[kinds, jnp.arange(len(half))], *arrays)


def boundary(
    x: Array, roll: Array, outline: tuple[Array, Array, Array, Array]
) -> tuple[Array, Array]:
    """Return wall overlap and the smallest signed box-to-edge clearance in metres."""
    v, n, _, active = outline
    basis = task.frame(roll)
    local = (basis @ x[..., :3, None])[..., 0]
    body = basis @ physics.rotation(x)
    overlap = jnp.abs(local[..., 0]) <= task.WALL_HALF + jnp.abs(body[..., 0, :]) @ task.BOX
    allowance = (n * (v - local[..., None, 1:])).sum(-1)
    support = jnp.abs(n @ body[..., 1:, :]) @ task.BOX
    return overlap, jnp.min(jnp.where(active, allowance - support, 1.0), -1)


def thumbnail(rgb: Array) -> Array:
    """Average-pool the central 32 x 40 crop in 2 x 2 cells and store RGB8."""
    crop = rgb[:, 14:46, 20:60]
    return (255 * crop.reshape(len(rgb), 16, 2, 20, 2, 3).mean((2, 4))).round().astype(jnp.uint8)
