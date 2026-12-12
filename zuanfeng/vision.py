"""Calibrated pinhole RGB rendering and image-only measurements of the illuminated frame."""

import json
import math

import jax
import jax.numpy as jnp

from crazyflow.paths import resource_path

from .deploy import calibrate

CAMERA = json.loads(resource_path("config/camera.json").read_text())
WIDTH, HEIGHT = CAMERA["image_width"], CAMERA["image_height"]
HFOV_DEG = CAMERA["hfov_deg"]
FOCAL = 0.5 * WIDTH / math.tan(math.radians(HFOV_DEG) / 2)
OFFSET = CAMERA["camera_offset"][0]
LED_WIDTH = 0.008
LED_RGB = (0.15, 0.90, 1.0)
TRAIN_WIDTH, TRAIN_HEIGHT = 80, 60
if (
    CAMERA["camera_rpy"] != [0.0, 0.0, 0.0]
    or CAMERA["camera_offset"][1:] != [0.0, 0.0]
    or CAMERA["camera_intrinsics"] is not None
):
    raise ValueError("This task uses the forward-facing, rectified OV5647 preset")


def _plane(height: int, width: int) -> tuple[jax.Array, jax.Array]:
    """Return pixel centers in focal-length units, positive to the left and upward."""
    f = FOCAL * width / WIDTH
    return (
        (width / 2 - 0.5 - jnp.arange(width))[None, None, :] / f,
        (height / 2 - 0.5 - jnp.arange(height))[None, :, None] / f,
    )


def render(
    pos: jax.Array,
    rotation: jax.Array,
    roll: jax.Array,
    half: jax.Array,
    key: jax.Array | None = None,
    *,
    augment: bool = False,
) -> jax.Array:
    """Render anti-aliased RGB on a smaller sensor grid with the same normalized calibration.

    Each scene supplies a gate-relative position, body-to-world rotation,
    gate roll in radians and two aperture half-sizes in metres. The output
    has shape (batch, 60, 80, 3) and values in [0, 1]. Supply a random key
    for exposure variation and enable augmentation to vary blur and pixel centers.
    """
    f = FOCAL * TRAIN_WIDTH / WIDTH
    y, z = _plane(TRAIN_HEIGHT, TRAIN_WIDTH)
    origin = pos + OFFSET * rotation[:, :, 0]
    c, s = jnp.cos(roll), jnp.sin(roll)
    u = (half[:, 0] + LED_WIDTH / 2)[:, None] * jnp.array([[-1, 1, 1, -1]])
    v = (half[:, 1] + LED_WIDTH / 2)[:, None] * jnp.array([[-1, -1, 1, 1]])
    points = jnp.stack(
        (jnp.zeros_like(u), c[:, None] * u - s[:, None] * v, s[:, None] * u + c[:, None] * v), -1
    )
    ray = (points - origin[:, None, :]) @ rotation
    # Protect against grazing views after the opening has left the frustum.
    depth = jnp.maximum(ray[..., 0], 0.04)
    uv = f * ray[..., 1:] / depth[..., None]
    blur = 0.59
    if augment:
        key, k = jax.random.split(key)
        jitter = jax.random.uniform(k, (3, len(pos), 1, 1), minval=-1.0, maxval=1.0)
        blur = blur + 0.05 * jitter[0]
        y = y + 0.025 * jitter[1] / f
        z = z + 0.025 * jitter[2] / f

    def bar(a: jax.Array, b: jax.Array, d: jax.Array) -> jax.Array:
        dy, dz = (b - a)[:, 0, None, None], (b - a)[:, 1, None, None]
        length = jnp.sqrt(dy * dy + dz * dz + 1e-6)
        cy, cz = y * f - a[:, 0, None, None], z * f - a[:, 1, None, None]
        dist = (dy * cz - dz * cy) / length
        along = (dy * cy + dz * cz) / length
        thickness = f * LED_WIDTH / d[:, None, None]
        sigma = jnp.sqrt(blur**2 + thickness**2 / 12)
        extent = jax.nn.sigmoid(1.8 * along / blur) - jax.nn.sigmoid(1.8 * (along - length) / blur)
        return extent * jnp.exp(-0.5 * (dist / sigma) ** 2)

    bars = jax.vmap(bar, in_axes=(1, 1, 1))(uv, jnp.roll(uv, -1, axis=1), depth)
    glow = jnp.where(origin[:, 0, None, None] < 0, bars.sum(0), 0.0)
    color = jnp.array(LED_RGB)
    if key is not None:
        color = color * jax.random.uniform(key, (len(pos), 1, 1, 1), minval=0.92, maxval=1.07)
    return jnp.clip(glow[..., None] * color, 0.0, 1.0)


def features(rgb: jax.Array) -> jax.Array:
    """Compute eight moments per image from a batch of floating RGB frames in [0, 1]."""
    _, h, w, _ = rgb.shape
    f = FOCAL * w / WIDTH
    y, z = _plane(h, w)
    weights = jax.nn.relu(0.45 * rgb[..., 1] + 0.55 * rgb[..., 2] - 0.5 * rgb[..., 0] - 0.015)
    mass = weights.sum((-1, -2))
    inv = 1 / jnp.maximum(mass, 0.01)

    def moment(x: jax.Array) -> jax.Array:
        return (weights * x).sum((-1, -2)) * inv

    cy, cz = moment(y), moment(z)
    blur = (0.59 / f) ** 2 if w == TRAIN_WIDTH else 0.0
    yy = moment(y * y) - cy * cy - blur
    zz = moment(z * z) - cz * cz - blur
    yz = moment(y * z) - cy * cz
    tr = jnp.maximum(yy + zz, 0.0005)
    r = jnp.sqrt(tr) * 1.51
    border = (jnp.abs(y) > (w / 2 - 1) / f) | (jnp.abs(z) > (h / 2 - 1) / f)
    confidence = jax.nn.relu(1 - 5 * moment(border))
    q = jnp.stack(
        [
            3 * cy,
            3 * cz,
            jnp.clip(cy / r, -4, 4),
            jnp.clip(cz / r, -4, 4),
            4 * r,
            0.91 * (yy - zz) / tr,
            0.91 * 2 * yz / tr,
            confidence,
        ],
        axis=-1,
    ) * jnp.minimum(1.0, mass[:, None] / 4)
    return calibrate(q, jnp) if w == WIDTH else q
