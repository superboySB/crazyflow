"""Run the frozen dani-yopo CrazyRL ToF actor on the shared cf21B_500 plant."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.spatial.transform import Rotation

from crazyflow import physics as ph

from . import pilot, ranging

WEIGHT = Path("assets/rgb_yopo/compare/ppo.npz")
MAX_THRUST = 0.775313294  # N, full scale in the CrazyRL action interface
DELAY = 4  # in 150 Hz ticks
PIXEL = (3.5 - np.arange(8)) * 20.955 / (8 * 20)
FRONT = np.stack((np.ones((8, 8)), *np.meshgrid(PIXEL, PIXEL)), -1).reshape(64, 3)
SIDE = np.array([[0, 1, 0], [0, -1, 0], [-1, 0, 0], [0, 0, -1]])
RAYS = np.concatenate((FRONT, SIDE)).astype("f")
OFFSETS = 0.02 * np.concatenate((np.tile((1, 0, 0), (64, 1)), SIDE)).astype("f")


def load():
    with np.load(WEIGHT, allow_pickle=False) as data:
        layers = tuple((data[f"actor_{i}_kernel"], data[f"actor_{i}_bias"]) for i in range(5))
        return jax.device_put((data["obs_mean"], data["obs_var"], layers))


def actor(params, obs):
    """Evaluate deterministic Gaussian means, then the environment's action map once."""
    mean, var, layers = params
    x = (obs - mean) / (jnp.sqrt(var) + 0.01)
    for kernel, bias in layers[:-1]:
        x = jax.nn.elu(x @ kernel + bias)
    kernel, bias = layers[-1]
    action = jnp.tanh(x @ kernel + bias)
    return action.at[:, 3].set((action[:, 3] + 1) * 0.5)


def observe(x, goal, boxes, history, previous, speed, first=False):
    """Update the ten 28-channel frames, appending only the latest camera scan."""
    rot = ph.rotation(x)
    n = len(x)
    # Front rays keep x=1 for optical depth. Auxiliary rays have unit length.
    origins = x[:, None, :3] + OFFSETS @ rot.mT
    ranges = jax.vmap(ranging.cast, in_axes=(0, 0, 0, None))(boxes, origins, RAYS @ rot.mT, 4.0)
    delta = goal - x[:, :3]
    xy = delta[:, :2] / (jnp.linalg.norm(delta[:, :2], axis=-1, keepdims=True) + 1e-6)
    target = speed * jnp.where(
        first, 1.0, jnp.minimum(jnp.linalg.norm(delta, axis=-1, keepdims=True), 1.0)
    )
    row = jnp.concatenate(
        (
            (x[:, None, 7:10] @ rot)[:, 0] * 25,
            rot.reshape(n, 9) * 127,
            x[:, 10:13] * 30,
            xy * 127,
            goal[:, 2:3] * 127,
            -delta[:, 2:3] * 30,
            target * 25,
            previous * 127,
            ranges[:, 64:] * 30,
        ),
        -1,
    )
    history = jnp.concatenate((history[:, 1:], row[:, None]), 1)
    return history, jnp.concatenate((history.reshape(n, -1), ranges[:, :64] * 30), -1)


def command(x, action):
    """Use the original attitude-to-rate outer loop, then the common CTBR allocator."""
    angles = Rotation.from_quat(x[:, 3:7]).as_euler("xyz")[:, :2]
    error = (action[:, :2] * (jnp.pi / 6) - angles + jnp.pi) % (2 * jnp.pi) - jnp.pi
    rates = 20 * error - 0.5 * x[:, 10:12]
    yaw = action[:, 2:3] * (jnp.pi / 1.5)
    thrust = action[:, 3:4] * (MAX_THRUST / ph.MASS)
    return jnp.clip(jnp.concatenate((thrust, rates, yaw), -1), ph.LOW, ph.HIGH)


def make(speed=1.5):
    """Return a batched 15 Hz policy rollout, leaving termination to the shared scorer."""
    params = load()

    @jax.jit(static_argnames=("seconds",))
    def run(start, goal, boxes, seconds):
        batch = len(start)
        yaw = jnp.arctan2(goal[:, 1] - start[:, 1], goal[:, 0] - start[:, 0])
        init = pilot.initialize(start, yaw)
        domain = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (batch, 4))

        def decision(state, step):
            x, history, previous = state
            history, obs = observe(x, goal, boxes, history, previous, speed, step == 0)
            action = actor(params, obs)
            # The reset buffer contains a yaw command, but the history starts at zero.
            delayed = jnp.where(step == 0, jnp.array([0.0, 0.0, 0.5, 0.0]), previous)

            def tick(x, i):
                held = jnp.where(i < DELAY, delayed, action)
                new = ph.tick(x, command(x, held), domain)
                return new, new

            new, ticks = jax.lax.scan(tick, x, jnp.arange(10))
            return (new, history, action), ticks

        history = jnp.zeros((batch, 10, 28))
        previous = jnp.zeros((batch, 4))
        initial = init, history, previous
        steps = round(seconds * 150)
        _, ticks = jax.lax.scan(decision, initial, jnp.arange((steps + 9) // 10))
        return ticks.reshape(-1, batch, 17).swapaxes(0, 1)[:, :steps]

    return run
