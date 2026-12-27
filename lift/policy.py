"""Shared per-agent Gaussian policy. The actor never reads the privileged critic data."""

import math

import jax
import jax.numpy as j
import numpy as np

from .control import geometric

MIX = ((1.0, 1.0, 1.0, 1.0), (-1.0, -1.0, 1.0, 1.0), (-1.0, 1.0, 1.0, -1.0), (-1.0, 1.0, -1.0, 1.0))
SCALE = (0.40, 0.18, 0.18, 0.24)


def init(key, widths, output_scale):
    layers = []
    for k, n, m in zip(
        jax.random.split(key, len(widths) - 1), widths[:-1], widths[1:], strict=True
    ):
        scale = output_scale if m == widths[-1] else 1.0
        layers.append((jax.random.normal(k, (n, m)) * scale / math.sqrt(n), j.zeros(m)))
    return tuple(layers)


def forward(params, x):
    for w, b in params[:-1]:
        x = j.tanh(x @ w + b)
    return x @ params[-1][0] + params[-1][1]


def rotate(x, vector):
    """World vector in body coordinates, using the measured rotation."""
    return (
        vector[..., 0:1] * x[..., 9:12]
        + vector[..., 1:2] * x[..., 12:15]
        + vector[..., 2:3] * x[..., 15:18]
    )


def features(x, xp=j):
    v = x[..., 18:21]
    relative = x[..., 6:9]
    if x.shape[-1] > 28:
        n = (x.shape[-1] - 28) // 3 + 1
        others = x[..., 28:31]
        if n > 2:
            others = xp.mean(
                xp.stack([x[..., 28 + 3 * i : 31 + 3 * i] for i in range(n - 1)], -2), axis=-2
            )
        mid = (relative + (n - 1) * others) / n
        pair = relative - others
    else:
        mid = relative
        pair = xp.zeros_like(mid)
    prev = x[..., 24:28]
    ctrl = (prev @ xp.transpose(xp.asarray(MIX))) * 0.25
    z = xp.ones_like(ctrl[..., 0:1])
    avg = 2 * (ctrl[..., 0:1] - 0.49)
    return xp.concatenate(
        [
            rotate(x, x[..., 0:3]),
            rotate(x, x[..., 3:6]),
            rotate(x, v),
            rotate(x, relative) * 3,
            rotate(x, mid) * 3,
            rotate(x, pair) * 3,
            x[..., 15:18] * 3 - z * xp.array([0.0, 0.0, 3.0]),
            x[..., 21:24] * 0.4,
            avg,
            ctrl[..., 1:] * 4,
            x[..., 2:3],
            x[..., 5:6],
            v[..., 2:3],
            relative[..., 2:3] * 3 - z,
        ],
        -1,
    )


def aligned(x, mode, xp=j):
    """The no-load observation puts body velocity in the payload velocity slot."""
    if mode == "free":
        return xp.concatenate([x[..., :18], x[..., 3:6], x[..., 21:]], -1)
    return x


def means(actor, obs, mode):
    if mode in ("plain", "ippo"):
        return forward(actor, obs)
    return j.tanh(forward(actor, features(aligned(obs, mode))))


def actuate(x, raw, mode):
    if mode in ("plain", "ippo"):
        return j.clip(raw, -1, 1)
    base = geometric(aligned(x, mode))
    delta = (raw * j.asarray(SCALE)) @ j.asarray(MIX)
    return j.clip(base + delta, -1, 1)


def corrected(actor, obs, gains):
    raw = means(actor, obs, "residual")
    if gains.ndim == 2:
        gains = gains[:, None, :]
    g = j.moveaxis(gains[..., :12], -1, 0)[..., None]
    return j.clip(geometric(obs, g) + (raw * gains[..., 12:]) @ j.asarray(MIX), -1.0, 1.0)


def act(actor, obs, mode="residual"):
    if mode == "tuned":
        return corrected(actor[0], obs, actor[1])
    return actuate(obs, means(actor, obs, mode), mode)


def save(path, actor, step, mode, n):
    other = {}
    if mode == "tuned":
        actor, gains = actor
        other["gains"] = gains
    np.savez_compressed(
        path,
        mode=mode,
        n=n,
        step=step,
        **other,
        **{f"w{i}": w for i, (w, _) in enumerate(actor)},
        **{f"b{i}": b for i, (_, b) in enumerate(actor)},
    )


def load(path):
    with np.load(path, allow_pickle=False) as data:
        count = len([k for k in data.files if k.startswith("w")])
        actor = tuple((j.array(data[f"w{i}"]), j.array(data[f"b{i}"])) for i in range(count))
        if "gains" in data.files:
            actor = actor, j.array(data["gains"])
        return actor, int(data["step"]), str(data["mode"]), int(data["n"])
