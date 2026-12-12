"""Standalone NumPy inference for one 25 Hz RGB stream and measured roll/pitch."""

from pathlib import Path

import numpy as np

# Match physics.NEUTRAL for the cf21B_500 model and the limits in policy.py.
_NEUTRAL = np.array([0, 0, 0, 0.5491380095481873], np.float32)
_LIMIT = np.array([np.pi / 6, np.pi / 6, np.pi / 1.5, 1], np.float32)
_LOWER = np.array([-_LIMIT[0], -_LIMIT[1], -_LIMIT[2], 0], np.float32)
_SCALE = np.array([0.35, 0.32, 0.35, 0.26], np.float32)
_RESIDUAL = np.array([0.22, 0.24, 0.25, 0.21], np.float32)
_GRU_SCALE = np.array([*_LIMIT[:3], 0.5], np.float32)
_OFFSET = np.array([0, 0, 0, 0.5], np.float32)
_INPUT = 8 + 2 + 4

_Y = (23.5 - np.arange(48, dtype=np.float32))[None, :] / 24
_Z = (17.5 - np.arange(36, dtype=np.float32))[:, None] / 24
_BORDER = (np.abs(_Y) > 23 / 24) | (np.abs(_Z) > 17 / 24)


def features(rgb: np.ndarray) -> np.ndarray:
    """Encode one 36x48 RGB frame as eight float32 moments, as in vision.features."""
    rgb = np.asarray(rgb)
    if rgb.shape != (36, 48, 3):
        raise ValueError("Expected one RGB image of shape (36, 48, 3)")
    if rgb.dtype == np.uint8:
        rgb = rgb.astype(np.float32) / 255
    elif rgb.dtype.kind == "f" and rgb.min() >= 0 and rgb.max() <= 1:
        rgb = rgb.astype(np.float32, copy=False)
    else:
        raise ValueError("Expected uint8 RGB or finite floating RGB in [0, 1]")

    weights = np.maximum(0, 0.45 * rgb[..., 1] + 0.55 * rgb[..., 2] - 0.5 * rgb[..., 0] - 0.055)
    mass = weights.sum()
    inv = 1 / np.maximum(mass, 1)

    def moment(value: np.ndarray) -> np.float32:
        return (weights * value).sum() * inv

    cy, cz = moment(_Y), moment(_Z)
    yy = moment(_Y * _Y) - cy * cy
    zz = moment(_Z * _Z) - cz * cz
    yz = moment(_Y * _Z) - cy * cz
    trace = np.maximum(yy + zz, (1 / 24) ** 2)
    radius = np.sqrt(trace)
    return np.array(
        [
            3 * cy,
            3 * cz,
            np.clip(cy / radius, -4, 4),
            np.clip(cz / radius, -4, 4),
            4 * radius,
            (yy - zz) / trace,
            2 * yz / trace,
            np.maximum(0, 1 - 5 * moment(_BORDER)),
        ],
        np.float32,
    ) * np.minimum(mass * 0.25, 1)


def _observation(rgb: np.ndarray, rp: np.ndarray, prev: np.ndarray) -> np.ndarray:
    return np.concatenate((features(rgb), rp * 3, (prev - _NEUTRAL) * 3))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -88, 88)))


def _elu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0) + np.expm1(np.minimum(x, 0))


def _linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Avoid starting a multithreaded BLAS kernel for a single vector.
    return np.einsum("i,ij->j", x, w) + b


def _mlp(layers: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray) -> np.ndarray:
    for w, b in layers[:-1]:
        x = _linear(x, w, b)
        x = x * _sigmoid(x)
    raw = np.tanh(_linear(x, *layers[-1]))
    base = _NEUTRAL if raw.size == 4 else _NEUTRAL + _RESIDUAL * raw[4:]
    return np.clip(base + _SCALE * raw[:4], _LOWER, _LIMIT)


def _gru(p: dict[str, np.ndarray], one: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def linear(x: np.ndarray, name: str) -> np.ndarray:
        return _linear(x, p[name + "_w"], p[name + "_b"])

    r, z, n = np.split(linear(linear(one, "embed"), "gru"), 3)
    rr, rz, rn = np.split(linear(h, "recurrent"), 3)
    keep = _sigmoid(z + rz)
    h = keep * h + (1 - keep) * np.tanh(n + _sigmoid(r + rr) * rn)
    latent = np.concatenate((_elu(linear(h, "hidden")), one[-6:]))
    mu = np.tanh(linear(_elu(linear(latent, "fuse")), "out"))
    return _OFFSET + _GRU_SCALE * mu, h


class RGBPolicy:
    """Stateful RGB controller for one sequence. Call reset before a new episode."""

    def __init__(self, checkpoint: str | Path) -> None:
        """Load a stacked RGB MLP or a recurrent RGB student from a policy NPZ."""
        with np.load(checkpoint, allow_pickle=False) as data:
            if "kind" not in data or str(data["kind"]) != "rgb":
                raise ValueError("RGBPolicy requires a checkpoint with kind='rgb'")
            p = {k: np.asarray(data[k], np.float32) for k in data.files if k != "kind"}
        if not all(np.isfinite(v).all() for v in p.values()):
            raise ValueError("Nonfinite policy weights")

        self._layers = []
        try:
            self._load(p)
        except (KeyError, IndexError) as exc:
            raise ValueError("Missing or malformed RGB policy parameters") from exc
        self.reset()

    def _load(self, p: dict[str, np.ndarray]) -> None:
        if "gru_w" in p:
            h = p["recurrent_w"].shape[0]
            embed, fuse = p["embed_b"].size, p["fuse_b"].size
            shapes = {
                "embed": (_INPUT, embed),
                "gru": (embed, 3 * h),
                "recurrent": (h, 3 * h),
                "hidden": (h, h),
                "fuse": (h + 6, fuse),
                "out": (fuse, 4),
            }
            if min(h, embed, fuse) == 0 or len(p.keys() - {"log_std"}) != len(shapes) * 2:
                raise ValueError("Invalid RGB GRU parameters")
            for name, shape in shapes.items():
                if p[name + "_w"].shape != shape or p[name + "_b"].shape != shape[1:]:
                    raise ValueError(f"Invalid RGB GRU layer {name}")
            self._params = p
            self._size = h
        else:
            width = p["w0"].shape[0]
            if not width or width % _INPUT or len(p) % 2:
                raise ValueError("Invalid RGB frame stack")
            self._size = width
            for i in range(len(p) // 2):
                w, b = p[f"w{i}"], p[f"b{i}"]
                if w.shape != (width, b.size) or b.ndim != 1:
                    raise ValueError(f"Invalid RGB MLP layer {i}")
                self._layers.append((w, b))
                width = b.size
            if width not in (4, 8):
                raise ValueError("Expected four or eight RGB MLP outputs")

    def reset(self) -> None:
        """Clear all history and use the nominal hover command for the initial input."""
        self._history = np.zeros(self._size, np.float32)
        self._prev = _NEUTRAL.copy()

    def predict(self, rgb: np.ndarray, roll: float, pitch: float) -> np.ndarray:
        """Consume one frame and angles in radians. Return roll, pitch, yaw rate, throttle."""
        rp = np.asarray([roll, pitch], np.float32)
        if rp.shape != (2,) or not np.isfinite(rp).all():
            raise ValueError("Expected finite scalar roll and pitch angles in radians")
        one = _observation(rgb, rp, self._prev)
        if self._layers:
            history = np.concatenate((one, self._history[:-_INPUT]))
            action = _mlp(self._layers, history)
        else:
            action, history = _gru(self._params, one, self._history)
        if not np.isfinite(action).all():
            raise FloatingPointError("Nonfinite action")
        self._prev, self._history = action.copy(), history
        return action
