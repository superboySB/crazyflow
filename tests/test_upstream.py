"""Compare event flags and score with the SingleJuggle PyTorch implementation."""

import os

import jax
import jax.numpy as jnp
import numpy as np

from juggle.physics import World
from juggle.task import events


def test_upstream_events():
    with np.load(os.getenv("CF_REFERENCE", "tests/reference.npz")) as data:
        pos = jnp.asarray(data["pos"])
        quat = jnp.asarray(data["quat"])
        zero = jnp.zeros_like(pos)

        def state(index):
            cmd, ball, speed = (jnp.asarray(data[k][index]) for k in ("cmd", "ball", "speed"))
            return World(pos, quat, zero, zero, jnp.zeros_like(quat), zero, zero, cmd, ball, speed)

        hit, true, high, wrong, reward, done = jax.jit(events)(
            state(0), state(1), 100, jnp.asarray(data["last"]), 35
        )
        flags = np.stack([hit, true, high, wrong, done], axis=1)
        np.testing.assert_array_equal(flags, data["flags"])
        print("N, hit, valid, high, wrong, done:", len(flags), *flags.sum(0))
        print("Maximum absolute reward error:", np.max(np.abs(reward - data["reward"])))
        np.testing.assert_allclose(reward, data["reward"], rtol=0, atol=3e-5)
