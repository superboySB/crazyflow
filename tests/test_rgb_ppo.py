"""CrazyRL deployment parity and common-plant smoke tests."""

import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow import physics as ph
from rgb_yopo import pilot
from rgb_yopo import ppo_tof as ppo


def test_frozen_crazyrl_actor():
    assert hashlib.sha256(ppo.WEIGHT.read_bytes()).hexdigest() == (
        "aa22c24446581c9c65ce025b0337b5faa0e01d29345bfd289b3bcb12d941a5bc"
    )
    params = ppo.load()
    # First two of 128 normalized probes evaluated by dani-yopo 961dea9 policy.act
    # and env.squash_action. The last output is throttle, not signed tanh.
    z = np.random.default_rng(77).normal(size=(128, 344)).astype("f")
    obs = np.asarray(params[0]) + z * (np.sqrt(np.asarray(params[1])) + 0.01)
    with jax.default_matmul_precision("highest"):
        actual = jax.jit(ppo.actor)(params, obs)
    np.testing.assert_allclose(
        actual[:2],
        [
            [-0.4419199, 0.00190836, -0.3118711, 0.58296824],
            [0.42672712, 0.45988566, -0.15032639, 0.6722744],
        ],
        atol=1e-5,
    )


def test_clean_camera_history_and_mapped_action():
    x = pilot.initialize(jnp.array([[0.0, 0.0, 1.25]]), jnp.zeros(1))
    boxes = jnp.array([[[2.1, 0, 1, 0.1, 3, 3], [0, 0, -0.1, 4, 4, 0.1]]])
    goal = jnp.array([[0.5, 0.0, 1.25]])
    action = jnp.array([[0.0, 0.0, 0.0, ph.MASS * 9.81 / ppo.MAX_THRUST]])
    history, obs = ppo.observe(x, goal, boxes, jnp.zeros((1, 10, 28)), action, 1.5)
    assert obs.shape == (1, 344)
    np.testing.assert_array_equal(history[0, :9], 0)
    np.testing.assert_allclose(obs[0, -64:] / 30, 1.98, atol=1e-6)
    np.testing.assert_allclose(history[0, -1, 24:] / 30, [4, 4, 4, 1.23], atol=1e-6)
    np.testing.assert_allclose(history[0, -1, 20:24] / 127, action[0])
    np.testing.assert_allclose(history[0, -1, 19] / 25, 0.75)
    np.testing.assert_allclose(ppo.command(x, action)[0], ph.HOVER, atol=1e-6)


def test_crazyrl_open_flight():
    # 16 headings, steady hover, no walls. Common scorer will truncate at first arrival.
    b = 16
    angles = np.arange(b) * (2 * np.pi / b)
    start = np.broadcast_to(np.array([0, 0, 1.6], "f"), (b, 3))
    goal = start + 14 * np.stack([np.cos(angles), np.sin(angles), np.zeros(b)], -1).astype("f")
    boxes = np.zeros((b, 40, 9), "f")
    boxes[:, 0, :6] = [0, 0, -0.1, 30, 30, 0.1]
    ticks = np.asarray(ppo.make()(start, goal, boxes, 25))
    assert ticks.shape == (b, 3750, 17)
    assert np.isfinite(ticks).all() and ticks[:, :, 2].min() > 0.1
    assert (np.linalg.norm(ticks[:, :, :3] - goal[:, None], axis=-1).min(-1) <= 0.5).all()
