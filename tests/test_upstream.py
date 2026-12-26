"""Compare 3v3 rulings with the reference from scripts/reference.py."""

import os

import jax
import jax.numpy as jnp
import numpy as np

from hcsp.rules import winner


def test_upstream_winner():
    with np.load(os.getenv("CF_REFERENCE", "tests/reference.npz")) as data:
        inputs = [jnp.asarray(data[k]) for k in ("pos", "racket", "turn", "ball", "last")]
        result = np.stack(jax.jit(winner)(*inputs), axis=-1)
        np.testing.assert_array_equal(result, data["win"])
        print("N, near, far, draw:", len(result), *result.sum(0))
