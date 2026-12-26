"""Metric AABBs, signed clearance and a rigid pinhole RGB-D camera (FLU axes)."""

import jax
import jax.numpy as jnp
import numpy as np

RADIUS = 0.10
FAR = 12.0
HEIGHT, WIDTH = 48, 80
SKY = (0.68, 0.82, 0.94)
SCENES = ("forest", "factory", "garage", "office", "park", "village")
_U, _V = np.meshgrid((39.5 - np.arange(WIDTH)) / 40, (23.5 - np.arange(HEIGHT)) / 40)
RAYS = np.stack((np.ones_like(_U), _U, _V), -1).astype("f")


def clearance(boxes, points):
    """Single scene. Signed point-to-box distance minus the vehicle sphere radius."""
    delta = jnp.abs(points[..., None, :] - boxes[:, :3]) - boxes[:, 3:6]
    outside = jnp.sqrt(jnp.maximum(jnp.sum(jax.nn.relu(delta) ** 2, -1), 1e-12))
    inside = jnp.minimum(jnp.max(delta, -1), 0.0)
    return jnp.min(outside + inside, -1) - RADIUS


def render(boxes, pos, rot, *, matte=False):
    """First surface intersection. Depth is optical Z in metres, RGB is [0,1]."""
    rays = RAYS @ rot.T
    inv = 1 / jnp.where(jnp.abs(rays) < 1e-7, 1e-7, rays)
    delta = boxes[:, :3] - pos
    mid, span = delta * inv[..., None, :], boxes[:, 3:6] * jnp.abs(inv[..., None, :])
    near = (mid - span).max(-1)
    far = (mid + span).min(-1)
    d = jnp.where((far >= near) & (near > 0.005), near, jnp.inf)
    idx = d.argmin(-1)
    hit = boxes[idx]
    depth = jnp.minimum(d.min(-1), FAR)
    xyz = pos + rays * depth[..., None]
    face = (jnp.abs(xyz - hit[..., :3]) - hit[..., 3:6]).argmax(-1)
    light = jnp.array([0.9, 0.75, 1.0])[face]
    if matte:
        # An independent appearance test with no grid, seams or colour cues.
        gray = jnp.mean(hit[..., 6:], -1) * light
        gray = 0.85 + (gray - 0.85) * jnp.exp(-0.055 * depth)
        gray = jnp.where(depth < FAR, gray, 0.85)
        return jnp.broadcast_to(gray[..., None], xyz.shape), depth
    # Texture is attached to the surface in world metres, shared across frames.
    uv = jnp.where(face[..., None] == jnp.arange(3), 0.25, xyz)
    checker = jnp.floor(uv * 2).sum(-1) % 2
    seam = ((uv * 2) % 1 < 0.035).any(-1)
    albedo = hit[..., 6:] * (light * (0.86 + 0.14 * checker - 0.13 * seam))[..., None]
    sky = jnp.asarray(SKY)
    color = sky + (albedo - sky) * jnp.exp(-0.055 * depth[..., None])
    return jnp.where((depth < FAR)[..., None], color, sky), depth


def untextured(boxes, pos, rot):
    return render(boxes, pos, rot, matte=True)


def scene(name, seed):
    """Held-out procedural layouts. Coordinates and half widths are in metres."""
    if name not in SCENES:
        raise ValueError(name)
    rng = np.random.default_rng(seed)
    rand = rng.uniform
    boxes = []

    def add(x, y, z, hx, hy, hz, color):
        boxes.append((x, y, z, hx, hy, hz, *color))

    outdoor = name in ("forest", "park", "village")
    ground = (0.42, 0.58, 0.31) if outdoor else (0.47, 0.51, 0.55)
    add(7, 0, -0.1, 11, 6, 0.1, ground)
    if not outdoor:
        add(7, 0, 4.1, 11, 6, 0.1, (0.82, 0.81, 0.73))
        for s in [-1, 1]:
            add(7, s * 6.1, 2, 11, 0.1, 2, (0.59, 0.65, 0.72))
    # Offset one obstacle into the direct line and vary the free side of the others.
    if name in ("forest", "park"):
        for i in range(17 if name == "forest" else 11):
            x = rand(2.8, 12.5) if i else rand(4, 6)
            y = rand(-5.5, 5.5) if i else rand(-0.18, 0.18)
            w = rand(0.11, 0.28)
            h = rand(2.9, 3.65)
            add(x, y, h / 2, w, w, h / 2, (0.49, 0.30, 0.16))
            add(x, y, h + 0.48, 3 * w, 3 * w, 0.55, (rand(0.15, 0.55), 0.59, 0.22))
        if name == "park":
            for x in (3, 7, 11):
                add(x, rand(-4, 4), 0.4, 0.33, 1, 0.4, (0.65, 0.41, 0.26))
    elif name == "village":
        for side in (-1, 1):
            for x in (2, 6, 10, 14):
                y = side * rand(3.1, 4.3)
                h = rand(2.5, 4.0)
                add(x, y, h / 2, 1.35, 1.6, h / 2, (0.86, rand(0.56, 0.8), 0.43))
                add(x, y, h, 1.48, 1.69, 0.16, (0.62, 0.25, 0.14))
        add(rand(4, 8), rand(-0.25, 0.25), 1.05, 0.48, 0.54, 1.05, (0.26, 0.48, 0.64))
    elif name == "garage":
        for x in (3.5, 7, 10.5):
            for y in (-4, -2, 0, 2, 4):
                add(x, y + rand(-0.49, 0.49), 2, 0.23, 0.23, 2, (0.91, 0.60, 0.18))
            add(x, 0, 3.65, 0.25, 6, 0.35, (0.55, 0.55, 0.58))
    elif name == "office":
        for x in (3.5, 7.2, 11):
            opening = rand(-1.65, 1.65)
            for side in (-1, 1):
                y = opening + side * 1.22
                add(x, (y + side * 6) / 2, 1.5, 0.12, (6 - side * y) / 2, 1.5, (0.31, 0.59, 0.64))
            add(x, 0, 3.5, 0.12, 6, 0.5, (0.86, 0.81, 0.71))
            add(x - 0.9, 3.7, 0.52, 0.51, 1.62, 0.52, (0.63, 0.44, 0.33))
    else:
        for i in range(16):
            x, y = (rand(3, 5), rand(-0.35, 0.35)) if not i else (rand(3, 12), rand(-5.5, 5.5))
            h = rand(1.0, 3.6) if i else 2.4
            add(
                x,
                y,
                h / 2,
                rand(0.25, 0.69),
                rand(0.24, 0.56),
                h / 2,
                [(0.75, 0.40, 0.16), (0.21, 0.42, 0.64), (0.58, 0.58, 0.54)][i % 3],
            )
    return np.asarray(boxes, "f"), np.array([0, 0, 1.6], "f"), np.array([14, 0, 1.6], "f")


def shade(boxes, pos, rot):
    """Test-only appearance shift. Fixed world-space light bands and cool twilight."""
    image, depth = render(boxes, pos, rot)
    p = pos + (RAYS @ rot.T) * depth[..., None]
    light = 0.66 + 0.27 * jnp.tanh(3 * jnp.cos(p[..., 0] * 3.1 + p[..., 1] * 1.8 + p[..., 2]))
    light = jnp.where(depth >= FAR, 0.88, light)
    color = image * jnp.array([0.76, 0.91, 1.17]) * light[..., None]
    return jnp.clip(color, 0, 1), depth
