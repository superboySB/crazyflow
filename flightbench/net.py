"""Small PPO actor/critic with log-probabilities in pre-tanh coordinates."""

import json
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

SHIFT = j.array([-0.44, 0.0, 0.0, 0.0])


def init(key, inputs, outputs):
    layers = []
    sizes = (inputs, 96, 96, outputs)
    for i, (m, n) in enumerate(zip(sizes[:-1], sizes[1:], strict=True)):
        k = jax.random.fold_in(key, i)
        gain = 0.025 if i == 2 else 1.25
        layers.append((jax.random.normal(k, (m, n)) * (gain / j.sqrt(m)), j.zeros(n)))
    return tuple(layers)


def predict(layers, obs):
    for w, b in layers[:-1]:
        obs = j.tanh(obs @ w + b)
    return obs @ layers[-1][0] + layers[-1][1]


def value(critic, obs):
    return predict(critic, obs)[..., 0]


def mean(actor, obs):
    return SHIFT + predict(actor, obs)


def save(path, weights, mode, model, step):
    np.savez_compressed(
        path,
        mode=mode,
        model=json.dumps(model),
        step=step,
        **{
            f"{i}{key}": np.asarray(v)
            for i, pair in enumerate(weights)
            for key, v in zip(("w", "b"), pair, strict=True)
        },
    )


def load(path):
    with np.load(Path(path), allow_pickle=False) as f:
        layers = tuple(
            (j.asarray(f[f"{i}w"]), j.asarray(f[f"{i}b"])) for i in range((len(f.files) - 3) // 2)
        )
        return layers, str(f["mode"]), json.loads(str(f["model"])), int(f["step"])
