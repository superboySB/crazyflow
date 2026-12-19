"""Roll-corrected, image-derived aperture features for the recurrent pilot."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from zuanfeng import policy

SIDE = 16
N_FEATURES = 2 * SIDE * SIDE
THUMB = 16 * 20 * 3


def enabled(params: policy.Params) -> bool:
    """Detect extra spatial observations in a single controller or in a stack."""
    return "image.weight" in params and params["image.weight"].shape[-1] > THUMB


def extend(p: policy.Params, check: np.ndarray) -> np.ndarray:
    """Preserve the teacher-initialized action map exactly when adding a visual input."""
    if enabled(p):
        return check
    w = p["image.weight"]
    if w.shape[-1] != THUMB or check.shape[-1] != 14 + THUMB:
        raise ValueError("Expected the original RGB thumbnail actor")
    p["image.weight"] = jnp.pad(w, ((0, 0), (0, N_FEATURES)))
    # Reuse the stored thumbnail to exercise the new input dimensions in the
    # deterministic sequence test without requiring an RGB trajectory archive.
    a = check[..., 14:].reshape(*check.shape[:2], 16, 20, 3)
    extra = np.concatenate([a[:, :, :, 2:18, 1], a[:, :, :, 2:18, 2]], -1)
    return np.concatenate([check, extra.reshape(*check.shape[:2], -1)], -1)


def _sample(signal: Array, y: Array, x: Array) -> Array:
    """Bilinearly sample a batch of images, with zero padding outside the frame."""
    b, h, w = signal.shape
    ii = jnp.floor(y).astype(jnp.int32)
    jj = jnp.floor(x).astype(jnp.int32)
    fy, fx = y - ii, x - jj

    def read(i: Array, j: Array) -> Array:
        valid = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        return jnp.where(
            valid, signal[jnp.arange(b)[:, None, None], i.clip(0, h - 1), j.clip(0, w - 1)], 0.0
        )

    upper = (1.0 - fx) * read(ii, jj) + fx * read(ii, jj + 1)
    lower = (1.0 - fx) * read(ii + 1, jj) + fx * read(ii + 1, jj + 1)
    return (1.0 - fy) * upper + fy * lower


def features(rgb: Array, rp: Array) -> Array:
    """Normalize the contour by its centre, RMS radius and observed vehicle roll.

    The second map estimates support by accumulating line intensity from all
    four cardinal directions. It is an appearance cue, not a collision test.
    """
    _, h, w, _ = rgb.shape
    lum = jax.nn.relu(0.55 * rgb[..., 2] + 0.45 * rgb[..., 1] - 0.5 * rgb[..., 0] - 0.015)
    weight = lum / jnp.maximum(lum.sum((1, 2), keepdims=True), 0.1)
    y = jnp.arange(h)[None, :, None]
    x = jnp.arange(w)[None, None, :]

    def moment(signal: Array) -> Array:
        return (signal * weight).sum((1, 2), keepdims=True)

    my, mx = moment(y), moment(x)
    radial = jnp.sqrt(jnp.maximum(moment((y - my) ** 2 + (x - mx) ** 2), 4.0))
    t = jnp.linspace(-1.75, 1.75, SIDE)
    c = jnp.cos(rp[:, 0, None, None])
    s = jnp.sin(rp[:, 0, None, None])
    dx, dy = t[None, None, :], t[None, :, None]
    gx = mx + radial * (c * dx + s * dy)
    gy = my + radial * (-s * dx + c * dy)
    norm = jnp.maximum(lum.max((1, 2), keepdims=True), 0.06)
    ink = _sample(lum, gy, gx) / norm

    def both(axis: int) -> Array:
        total = ink.sum(axis, keepdims=True)
        left = jnp.cumsum(ink, axis) - 0.5 * ink
        return jnp.minimum(left, total - left)

    enclosed = jnp.clip(1.6 * jnp.minimum(both(1), both(2)), 0.0, 1.0) * (1.0 - ink)
    return jnp.stack([ink, enclosed], -1).reshape(len(rgb), N_FEATURES)
