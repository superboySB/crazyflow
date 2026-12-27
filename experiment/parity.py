"""Cross-check a recorded batch of calls from the native player using only JAX."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .control import control


def forward(params, x):
    mean, variance, *layers = params
    a = jnp.clip((x - mean) / (jnp.sqrt(variance) + 1e-8), -5.0, 5.0)
    for i in range(0, len(layers), 2):
        a = a @ layers[i].T + layers[i + 1]
        if i + 2 < len(layers):
            a = jax.nn.elu(a)
    return a


def compare(path, controller=None):
    with np.load(path, allow_pickle=False) as x:
        obs = x["obs"]
        truth = x["command"]
        if controller is None:
            params = [jnp.asarray(x[f"w{k}"], dtype=jnp.float32) for k in range(12)]
            if params[0].ndim == 1:
                output = jax.jit(forward)(params, jnp.asarray(obs))
            else:
                output = jax.jit(jax.vmap(forward))(params, jnp.asarray(obs))
        else:
            params = jnp.array(json.loads(controller.read_text())["parameters"])
            output = jax.jit(lambda o: control(jnp, o[..., -45:], params))(jnp.asarray(obs))
        err = np.abs(np.array(output) - truth)
        np.testing.assert_allclose(output, truth, rtol=4e-5, atol=5e-5)
        return dict(
            rows=int(np.prod(obs.shape[:-1])), maximum=float(err.max()), mean=float(err.mean())
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("record", type=Path)
    p.add_argument("--controller", type=Path)
    args = p.parse_args()
    print(compare(args.record, args.controller))
