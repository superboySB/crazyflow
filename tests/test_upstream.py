"""Compare line of sight, evasion and rewards against the upstream PyTorch task."""

import os

import jax
import jax.numpy as jnp
import numpy as np

from pursuit.task import blocked, evader_force, evader_velocity, score


@jax.jit
def step(pos, vel, prey, cyl):
    hidden = blocked(pos, prey, cyl)
    force = evader_force(pos, prey, cyl, hidden)
    speed = evader_velocity(force)
    scores = score(pos, vel, prey, cyl, hidden)
    collision = (scores.cylinder + scores.wall + scores.pair) > 0
    return dict(
        hidden=hidden,
        force=force,
        speed=speed,
        capture=scores.capture,
        collision=collision,
        reward=scores.reward,
    )


def test_upstream_pursuit():
    with np.load(os.getenv("CF_REFERENCE", "tests/reference.npz")) as data:
        result = step(*(jnp.asarray(data[k]) for k in ("pos", "vel", "prey", "cyl")))
        for name in ("hidden", "capture", "collision"):
            print(name, result[name].size, "positive", np.asarray(result[name]).sum())
            np.testing.assert_array_equal(result[name], data[name])
        for name in ("force", "speed", "reward"):
            error = np.abs(result[name] - data[name])
            print(
                name,
                "max absolute error",
                np.max(error),
                "max scaled",
                np.max(error / np.maximum(np.abs(data[name]), 1.0)),
            )
            np.testing.assert_allclose(result[name], data[name], rtol=2e-4, atol=2e-4)
