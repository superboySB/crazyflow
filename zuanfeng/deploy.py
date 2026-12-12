"""Standalone NumPy RGB GRU for one 640×480 camera and measured roll/pitch."""

import math
from pathlib import Path
from types import ModuleType
from typing import TypeVar

import numpy as np

_Array = TypeVar("_Array")

# Match the rectified 120° OV5647 preset in config/camera.json. Keep this file
# self-contained so it needs only a policy checkpoint when copied elsewhere.
_WIDTH, _HEIGHT = 640, 480
_FOCAL = (_WIDTH / 2) / math.tan(math.radians(120) / 2)
_Y = (_WIDTH / 2 - 0.5 - np.arange(_WIDTH, dtype=np.float32))[None, :] / _FOCAL
_Z = (_HEIGHT / 2 - 0.5 - np.arange(_HEIGHT, dtype=np.float32))[:, None] / _FOCAL
_BORDER = (np.abs(_Y) > (_WIDTH / 2 - 1) / _FOCAL) | (np.abs(_Z) > (_HEIGHT / 2 - 1) / _FOCAL)

# Match physics.NEUTRAL for cf21B_500 and the RGB actor's action scaling.
_NEUTRAL = np.array([0, 0, 0, 0.5491380095481873], np.float32)
_SCALE = np.array([np.pi / 6, np.pi / 6, np.pi / 1.5, 0.5], np.float32)
_OFFSET = np.array([0, 0, 0, 0.5], np.float32)


_GRID_F = np.float32(_FOCAL / 8)
_GRID_Y = (39.5 - np.arange(80, dtype=np.float32))[None, :] / _GRID_F
_GRID_Z = (29.5 - np.arange(60, dtype=np.float32))[:, None] / _GRID_F
_GRID_BORDER = (np.abs(_GRID_Y) > 39 / _GRID_F) | (np.abs(_GRID_Z) > 29 / _GRID_F)


def _detect(rgb: np.ndarray, rp: np.ndarray) -> tuple[float, np.ndarray]:
    """Estimate the angular half-width and four rays through the LED corners."""
    missing = 0.0, np.zeros((4, 2), np.float32)
    # Restrict computations to candidate illuminated pixels on the dark background.
    idx = np.flatnonzero(rgb[..., 2] > 3)
    if idx.size < 16 or idx.size > 27000:
        return missing
    row, col = np.divmod(idx, 640)
    img = rgb[row, col].astype(np.float32) / 255
    w = np.maximum(0.45 * img[:, 1] + 0.55 * img[:, 2] - 0.5 * img[:, 0] - 0.015, 0.0)
    y = (319.5 - col.astype(np.float32)) / np.float32(_FOCAL)
    z = (239.5 - row.astype(np.float32)) / np.float32(_FOCAL)

    # Level the rays and account for the area Jacobian of the perspective warp.
    ca, cb = np.cos(rp)
    sa, sb = np.sin(rp)
    v = sa * y + ca * z
    scale = 1 / np.maximum(cb + sb * v, 0.25)
    y, z = (ca * y - sa * z) * scale, (cb * v - sb) * scale
    w *= scale**3
    if w.sum() <= 15.0:
        return missing

    def mean(a: np.ndarray, weight: np.ndarray) -> np.float32:
        return (a * weight).sum() / np.maximum(weight.sum(), 1e-8)

    # PCA gives an initial alignment. A rectangular outline of half-sizes a,b
    # has trace (a+b)^2/3. The nominal LED centerline aspect ratio is b/a ≈ .232.
    cy, cz = mean(y, w), mean(z, w)
    dy, dz = y - cy, z - cz
    yy, zz, yz = mean(dy * dy, w), mean(dz * dz, w), mean(dy * dz, w)
    theta = 0.5 * np.arctan2(2 * yz, yy - zz)
    cs, sn = np.cos(theta), np.sin(theta)
    u, v = cs * dy + sn * dz, cs * dz - sn * dy
    s0 = np.sqrt(3 * np.maximum(yy + zz, 1e-10)) / 1.232

    # Exclude the end caps, then fit each long edge by weighted least squares.
    def horizontal(mask: np.ndarray) -> tuple[np.float32, np.float32]:
        x0 = mean(u, mask)
        slope = (mask * (u - x0) * v).sum() / np.maximum((mask * (u - x0) ** 2).sum(), 1e-10)
        return slope, mean(v, mask) - slope * x0

    inner = w * (np.abs(u) < 0.84 * s0)
    a1, b1 = horizontal(inner * (v > 0))
    a2, b2 = horizontal(inner * (v < 0))
    slope = (a1 + a2) * 0.5
    offv = (b1 + b2) * 0.5
    ht = (b1 - b2) * 0.5

    # Measure the two short edges inside a band between the fitted long edges.
    side = w * (np.abs(v - offv - slope * u) < 0.64 * ht)
    left, right = side * (u > 0), side * (u < 0)
    if min(left.sum(), right.sum()) <= 1.0:
        return missing
    u1, u2 = mean(u + v * slope, left), mean(u + v * slope, right)
    s = (u1 - u2) * 0.5
    if not (0.06 < s < 0.8 and 0.14 * s < ht < 0.36 * s and 0.75 * s < s0 < 1.3 * s):
        return missing

    def vertical(mask: np.ndarray) -> tuple[np.float32, np.float32]:
        mid = mean(v, mask)
        grad = (mask * (v - mid) * u).sum() / np.maximum((mask * (v - mid) ** 2).sum(), 1e-10)
        # Short edges span few pixels at range. Favor perpendicular lines there.
        grad = np.clip(grad + slope, -0.07, 0.07) * np.clip((s - 0.15) * 4.0, 0.0, 1.0) - slope
        return grad, mean(u, mask) - mid * grad

    d1, e1 = vertical(left)
    d2, e2 = vertical(right)
    a = np.array([a2, a2, a1, a1])
    b = np.array([b2, b2, b1, b1])
    d = np.array([d2, d1, d1, d2])
    e = np.array([e2, e1, e1, e2])
    # Intersect v=a*u+b and u=d*v+e, then undo both leveling rotations.
    uh = (e + b * d) / np.maximum(1.0 - a * d, 0.25)
    vh = a * uh + b
    yh = cy + cs * uh - sn * vh
    zh = cz + sn * uh + cs * vh
    inv = 1.0 / np.maximum(cb - sb * zh, 0.25)
    horizontal_ray, up = yh * inv, (sb + cb * zh) * inv
    rays = np.stack([ca * horizontal_ray + sa * up, ca * up - sa * horizontal_ray], -1)
    return s, rays


def _remap(scale: float, uv: np.ndarray, rp: np.ndarray) -> np.ndarray:
    """Render one set of measured LED rays on the training grid and encode its moments."""
    a, b = np.asarray(rp, np.float32)
    uv = np.asarray(uv, np.float32)
    denom = np.cos(b) + np.sin(b) * (np.sin(a) * uv[:, 0] + np.cos(a) * uv[:, 1])
    # Known LED strip width divided by the nominal centerline half-span.
    # Angular size is inferred entirely from the four observed lines.
    width_ratio = 0.008 / 0.1357647
    uv = _GRID_F * uv
    dy, dz = (np.roll(uv, -1, axis=0) - uv).T[:, :, None, None]
    length = np.sqrt(dy * dy + dz * dz + 1e-6)
    cy = _GRID_Y * _GRID_F - uv[:, 0, None, None]
    cz = _GRID_Z * _GRID_F - uv[:, 1, None, None]
    dist = (dy * cz - dz * cy) / length
    along = (dy * cy + dz * cz) / length
    thickness = (_GRID_F * width_ratio * scale * np.maximum(denom, 0.3))[:, None, None]
    blur = 0.59
    sigma = np.sqrt(blur**2 + thickness**2 / 12)

    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(x, -88, 88)))

    extent = sigmoid(1.8 * along / blur) - sigmoid(1.8 * (along - length) / blur)
    glow = (extent * np.exp(-0.5 * (dist / sigma) ** 2)).sum(0)
    weights = np.maximum(
        0.45 * np.minimum(0.9 * glow, 1.0)
        + 0.55 * np.minimum(glow, 1.0)
        - 0.5 * np.minimum(0.15 * glow, 1.0)
        - 0.015,
        0.0,
    )
    return _moments(weights, _GRID_Y, _GRID_Z, _GRID_BORDER, (blur / _GRID_F) ** 2)


def _moments(
    weights: np.ndarray, y: np.ndarray, z: np.ndarray, border: np.ndarray, blur: float | np.float32
) -> np.ndarray:
    """Encode weighted pixel centers after subtracting the blur variance on each axis."""
    mass = weights.sum()
    if mass == 0:
        return np.zeros(8, np.float32)
    inv = 1 / np.maximum(mass, 0.01)

    def moment(value: np.ndarray) -> np.float32:
        return (weights * value).sum() * inv

    cy, cz = moment(y), moment(z)
    yy = moment(y * y) - cy * cy - blur
    zz = moment(z * z) - cz * cz - blur
    yz = moment(y * z) - cy * cz
    trace = np.maximum(yy + zz, 0.0005)
    radius = np.sqrt(trace) * 1.51
    q = np.array(
        [
            3 * cy,
            3 * cz,
            np.clip(cy / radius, -4, 4),
            np.clip(cz / radius, -4, 4),
            4 * radius,
            0.91 * (yy - zz) / trace,
            0.91 * 2 * yz / trace,
            np.maximum(0, 1 - 5 * moment(border)),
        ],
        np.float32,
    ) * np.minimum(1, mass / 4)
    return q


def calibrate(q: _Array, xp: ModuleType = np) -> _Array:
    """Match solid LED moments to the antialiased training sensor.

    Pass the array module matching the input moments, with NumPy as the default.
    Gains were estimated from paired images on the same trajectories.
    The apparent radius is the only variable used to choose the gains.
    """
    scale = xp.clip(q[..., 4], 0.36, 2.8)
    horizontal = xp.clip(0.035 * scale, 0.014, 0.087)
    vertical = 0.4 * horizontal
    radius = xp.clip(0.13 * (scale - 0.38), 0.0, 0.027) + xp.maximum(scale - 1.2, 0.0) * 0.007
    anisotropy = 0.007 + xp.maximum(0.6 - scale, 0.0) * 0.03 + xp.maximum(scale - 1.0, 0.0) * 0.01
    return q * xp.stack(
        [
            1 - horizontal,
            1 - vertical,
            (1 - horizontal) / (1 - radius),
            (1 - vertical) / (1 - radius),
            1 - radius,
            1 - anisotropy,
            1 - anisotropy,
            xp.ones_like(radius),
        ],
        axis=-1,
    )


def features(rgb: np.ndarray) -> np.ndarray:
    """Encode a single uint8 (480, 640, 3) RGB image as eight float32 moments."""
    rgb = np.asarray(rgb)
    if rgb.shape != (_HEIGHT, _WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a single uint8 RGB frame of shape (480, 640, 3)")
    image = rgb.astype(np.float32)
    image /= 255
    weights = np.maximum(
        0, 0.45 * image[..., 1] + 0.55 * image[..., 2] - 0.5 * image[..., 0] - 0.015
    )
    return calibrate(_moments(weights, _Y, _Z, _BORDER, 0.0))


def encode(rgb: np.ndarray, rp: np.ndarray) -> np.ndarray:
    """Use measured corners when all four bars are visible and raw moments for partial views."""
    if rgb.shape != (_HEIGHT, _WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a single uint8 RGB frame of shape (480, 640, 3)")
    if not np.any(rgb):
        return np.zeros(8, np.float32)
    scale, rays = _detect(rgb, rp)
    weight = np.clip((0.78 - scale) * 8.0, 0.0, 1.0) if scale else 0.0
    if weight == 0:
        return features(rgb)
    corrected = _remap(scale, rays, rp)
    if weight == 1:
        return corrected
    return weight * corrected + (1 - weight) * features(rgb)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -88, 88)))


def _elu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0) + np.expm1(np.minimum(x, 0))


def _gru(p: dict[str, np.ndarray], obs: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def linear(x: np.ndarray, name: str) -> np.ndarray:
        # Avoid launching a multithreaded BLAS kernel for a single vector.
        return np.einsum("i,ij->j", x, p[name + "_w"]) + p[name + "_b"]

    r, z, n = np.split(linear(linear(obs, "embed"), "gru"), 3)
    rr, rz, rn = np.split(linear(h, "recurrent"), 3)
    keep = _sigmoid(z + rz)
    h = keep * h + (1 - keep) * np.tanh(n + _sigmoid(r + rr) * rn)
    latent = np.concatenate((_elu(linear(h, "hidden")), obs[-6:]))
    mu = np.tanh(linear(_elu(linear(latent, "fuse")), "out"))
    return _OFFSET + _SCALE * mu, h


def _load(checkpoint: str | Path) -> dict[str, np.ndarray]:
    with np.load(checkpoint, allow_pickle=False) as data:
        if "kind" not in data or str(data["kind"]) != "rgb":
            raise ValueError("RGBPolicy requires a checkpoint with kind='rgb'")
        names = {"embed", "gru", "recurrent", "hidden", "fuse", "out"}
        keys = {name + suffix for name in names for suffix in ("_w", "_b")}
        # Ignore the exploration variance in the original warm start.
        if set(data.files) - {"kind", "log_std"} != keys:
            raise ValueError("Expected an RGB GRU checkpoint")
        p = {k: np.asarray(data[k], np.float32) for k in keys}
    h = p["hidden_b"].size
    shapes = {
        "embed": (14, 128),
        "gru": (128, 3 * h),
        "recurrent": (h, 3 * h),
        "hidden": (h, h),
        "fuse": (h + 6, 128),
        "out": (128, 4),
    }
    for name, shape in shapes.items():
        if h == 0 or p[name + "_w"].shape != shape or p[name + "_b"].shape != shape[1:]:
            raise ValueError(f"Invalid RGB GRU layer {name}")
    if not all(np.isfinite(v).all() for v in p.values()):
        raise ValueError("Nonfinite policy weights")
    return p


class RGBPolicy:
    """Stateful 25 Hz RGB controller. Use a separate instance for each camera stream."""

    def __init__(self, checkpoint: str | Path) -> None:
        """Load a recurrent RGB actor from an NPZ, ready for the first image."""
        self._params = _load(checkpoint)
        self.reset()

    def reset(self) -> None:
        """Begin a new episode with zero memory and the nominal hover command."""
        self._history = np.zeros_like(self._params["hidden_b"])
        self._prev = _NEUTRAL.copy()

    def predict(self, rgb: np.ndarray, roll: float, pitch: float) -> np.ndarray:
        """Consume one RGB frame and two angles in radians.

        Returns the float32 roll and pitch commands (rad), yaw rate (rad/s)
        and throttle (0 to 1). The next call assumes this command was executed.
        """
        if any(np.ndim(a) != 0 or np.asarray(a).dtype.kind not in "iuf" for a in (roll, pitch)):
            raise ValueError("Expected scalar roll and pitch angles in radians")
        rp = np.asarray([roll, pitch], np.float32)
        if not np.isfinite(rp).all():
            raise ValueError("Expected finite roll and pitch angles in radians")
        obs = np.concatenate((encode(np.asarray(rgb), rp), rp * 3, (self._prev - _NEUTRAL) * 3))
        action, history = _gru(self._params, obs, self._history)
        if not np.isfinite(action).all() or not np.isfinite(history).all():
            raise FloatingPointError("Nonfinite RGB policy output")
        self._prev, self._history = action.copy(), history
        return action
