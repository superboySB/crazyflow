"""Tests of time alignment, observation paths, and the experimental losses."""

import jax
import jax.numpy as jnp
import numpy as np
from data import forward
from sun import intents, sadl, sigreg
from train import export, init, objective, predict, windows

from crazyflow.tof.policy import act, load_policy


def test_reset_barriers(tmp_path):
    t = np.arange(7)[:, None] + np.arange(2)[None, :] * 10
    x = t[..., None].astype(float)
    p = tmp_path / "trace.npz"
    np.savez(p, x=x, u=x, z=x, labels=x + 1, done=(t == 2))
    d, y, _ = windows(p, 2, sequence=True)
    np.testing.assert_array_equal(d["x"].ravel(), [0, 10, 11, 12, 3, 13, 4, 14])
    np.testing.assert_array_equal(d["nxt"], d["x"] + 1)
    np.testing.assert_array_equal(d["previous"].ravel(), [0, 0, 10, 11, 0, 12, 3, 13])
    np.testing.assert_array_equal(y, d["goal"])
    np.testing.assert_array_equal(d["u"][:, 1:], d["x"] + 1)


def test_export_and_causality(tmp_path):
    w = init(7, 4)
    x = jax.random.normal(jax.random.key(2), (16, 344))
    batch = dict(x=x, u=jnp.ones((16, 16)), z=jnp.ones((16, 64)), target=jnp.ones((16, 64)))
    _, u, _ = predict(w, batch, 1)
    _, other, _ = predict(w, {**batch, "u": -batch["u"]}, 1)
    np.testing.assert_array_equal(u, other)
    # Zero auxiliary coefficient and BC induce the same encoder gradient.
    grad = jax.grad(lambda w, mode, c: objective(w, batch, mode, c)[0])
    np.testing.assert_array_equal(
        grad(w, 0, 0.05)["encoder"][0]["kernel"], grad(w, 1, 0.0)["encoder"][0]["kernel"]
    )
    p = tmp_path / "model.npz"
    export(p, w, {"obs_mean": jnp.zeros(344), "obs_var": jnp.ones(344)}, {}, 16)
    _, actor = load_policy(p)
    raw = act(actor, x * 1.01)
    np.testing.assert_allclose(raw, forward(actor, x * 1.01)[2], atol=1.0e-6)
    np.testing.assert_allclose(jnp.tanh(raw), u, atol=1.0e-6)


def test_stopped_targets():
    h = jax.random.normal(jax.random.key(9), (96, 3, 32)) + 3.0
    z = h[:, :, :16] - 3.0
    d, d0 = sigreg(z, jax.random.normal(jax.random.key(1), (16, 32)))
    assert sadl(h, z, d, d0) > 0
    assert sadl(h, z, d0, d0) == 0
    assert jnp.all(jax.grad(sadl, 1)(h, z, d, d0) == 0)
    g = jax.grad(lambda z: intents(z).sum())(z)
    assert jnp.all(g[:, 2] == 0) and jnp.all(g[:, 1] == 1)


def test_time_locked_randomness():
    """One world's termination must not change other worlds' subsequent random draws."""
    from types import SimpleNamespace

    from eval import make_evaluator
    from flax import struct

    @struct.dataclass
    class State:
        obs: jax.Array
        key: jax.Array
        t: jax.Array

    def step(s, u):
        done = jnp.stack([u[0, 0] > 0, s.t == 3])
        key = jax.random.split(s.key)[0]
        k = jnp.where(done.any(), jax.random.split(key)[0], key)
        result = SimpleNamespace(
            done=done,
            success=done,
            collision=~done & False,
            instability=~done & False,
            terminal_pos=jnp.zeros((2, 3)),
            reward=jax.random.uniform(s.key, (2,)),
        )
        return State(s.obs, k, s.t + 1), result

    def model(bias):
        return dict(
            obs_mean=jnp.zeros(1),
            obs_var=jnp.ones(1),
            actor=({"kernel": jnp.zeros((1, 4)), "bias": jnp.full(4, float(bias))},),
        )

    start = State(jnp.zeros((2, 1)), jax.random.PRNGKey(5), jnp.array(0))
    env = SimpleNamespace(num_envs=2, config=SimpleNamespace(max_episode_steps=6), step=step)
    score = make_evaluator(env, True)
    first = score(model(1), start)
    second = score(model(-1), start)
    np.testing.assert_array_equal(first[1], [1, 4])
    np.testing.assert_array_equal(second[1], [6, 4])
    np.testing.assert_array_equal(first[0][1], second[0][1])

    def invalid_reward(s, u):
        updated, record = step(s, u)
        record.reward = record.reward.at[0].set(jnp.nan)
        return updated, record

    env.step = invalid_reward
    reward, steps, end = make_evaluator(env, True)(model(1), start)
    np.testing.assert_array_equal(end, [4, 1])
    assert steps[0] == 1 and reward[0] == 0
