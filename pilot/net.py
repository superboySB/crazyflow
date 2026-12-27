"""Separate actor and critic. Save only the deterministic actor for deployment."""

from pathlib import Path

import jax
import jax.numpy as j
import numpy as np


def init(key, width, outputs):
    sizes = [width, 96, 96, outputs]

    def layer(k, i, o, gain):
        w = jax.random.normal(k, (i, o)) * gain / j.sqrt(i)
        return w, j.zeros((o,))

    return tuple(
        layer(k, i, o, g)
        for k, i, o, g in zip(
            jax.random.split(key, 3), sizes[:-1], sizes[1:], [1.0, 1.0, 0.01], strict=True
        )
    )


def predict(net, obs):
    x = obs
    for w, b in net[:-1]:
        x = j.tanh(x @ w + b)
    return x @ net[-1][0] + net[-1][1]


def save(path, method, params):
    arrays = {
        f"{name}{i}": np.asarray(a)
        for i, layer in enumerate(params)
        for name, a in zip("wb", layer, strict=True)
    }
    np.savez(Path(path), method=method, **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return str(f["method"]), tuple(
            tuple(j.asarray(f[f"{n}{i}"]) for n in "wb") for i in range(3)
        )
