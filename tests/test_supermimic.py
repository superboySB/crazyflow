"""Check separation of Crazyflow data, model gradients and the exported RGB actor."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import physics as ph
from zuanfeng import policy as net
from zuanfeng import supermimic as sm
from zuanfeng import task
from zuanfeng.rollout import rollout


def _args() -> argparse.Namespace:
    return argparse.Namespace(
        batch=3, steps=4, warmup=1, seed=12, lr=3e-5, noise=0.02, model_updates=2, horizon=5
    )


def test_lambda_returns_respect_terminal_and_truncated_flights() -> None:
    rewards = jnp.asarray([[0.4, 0.4], [-0.2, -0.2]])
    values = jnp.asarray([[0.0, 0.0], [0.3, 0.3], [0.0, 1.5]])
    result = sm.lambda_returns(rewards, values)
    final = -0.2 + sm.GAMMA * values[-1]
    initial = 0.4 + sm.GAMMA * ((1 - sm.LAMBDA) * 0.3 + sm.LAMBDA * final)
    np.testing.assert_allclose(result, jnp.stack([initial, final]), atol=1e-6)


def test_real_collection_replays_rgb_rate_controller() -> None:
    s = task.sample(jax.random.key(12), 3, max_roll=40.0)
    p = net.init_rate(jax.random.key(13))
    draw = jax.jit(sm.collect)
    path = draw(p, s, jax.random.key(14), jnp.array(0.0))
    trace = jax.jit(lambda a, b: rollout(a, b, augment=True))(p, s)
    np.testing.assert_allclose(path.following, trace.ticks[:, -1], rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(path.prev[1:], path.action[:-1])
    np.testing.assert_array_equal(path.history[0], net.empty_history(p, 3))
    poisoned = s._replace(ref=jnp.full_like(s.ref, jnp.nan))
    other = draw(p, poisoned, jax.random.key(14), jnp.array(0.0))
    np.testing.assert_array_equal(other.action, path.action)
    assert jnp.isnan(other.reward).all()


def test_imagination_uses_terminal_critic_only_before_task_end() -> None:
    p = net.init_rate(jax.random.key(17))
    s = task.sample(jax.random.key(18), 3, max_roll=40.0)
    carry, _, _ = sm.make_step(_args(), p)
    model = carry[2]
    critic = jax.tree.map(jnp.zeros_like, carry[4])
    critic["b2"] = jnp.array([2.0])
    path = jax.jit(sm.collect)(p, s, jax.random.key(19), jnp.array(0.0))
    start = jnp.array([0, task.N - 5, 10])
    keys = jax.random.split(jax.random.key(20), 5)
    loss, (rewards, _, terminal) = jax.jit(sm.imagine)(p, model, critic, s, path, start, keys)
    np.testing.assert_array_equal(terminal, [2.0, 0.0, 2.0])
    expected = (rewards * sm.GAMMA ** jnp.arange(5)[:, None]).sum(0) + sm.GAMMA**5 * terminal
    np.testing.assert_allclose(loss, -expected.mean() / 5, atol=1e-6)
    pred = sm.model_step(
        model, s.initial, ph.NEUTRAL[None].repeat(3, 0), path.action[0], s.disturbances[0].mean(0)
    )
    np.testing.assert_allclose(jnp.linalg.norm(pred[:, 3:7], axis=-1), 1.0, atol=1e-6)


def test_warmup_trains_model_and_critic_before_actor(tmp_path: Path) -> None:
    p = net.init_rate(jax.random.key(4))
    carry, advance, names = sm.make_step(_args(), p)
    step = jax.jit(advance)
    s = task.sample(jax.random.key(5), 3, max_roll=40.0)
    first, stats = step(carry, s, jax.random.key(6))
    assert np.isfinite(stats).all()
    assert stats[names.index("actor_active")] == 0
    for key in p:
        np.testing.assert_array_equal(first[0][key], p[key])
    assert not np.array_equal(first[2]["w2"], carry[2]["w2"])
    assert not np.array_equal(first[4]["w2"], carry[4]["w2"])
    second, stats = step(first, s, jax.random.key(7))
    assert np.isfinite(stats).all()
    assert stats[names.index("actor_active")] == 1 and stats[names.index("gradient_norm")] > 0
    assert not np.array_equal(second[0]["rate_w"], p["rate_w"])
    checkpoint = tmp_path / "policy.npz"
    net.save(checkpoint, second[0])
    restored = net.load_policy(checkpoint)
    assert net.is_rate(restored) and set(restored) == set(p)
    with pytest.raises(ValueError, match="rate policy"):
        sm.make_step(_args(), {"out_w": p["rate_w"]})


def test_supertrack_integrates_body_acceleration_and_rotor_delta() -> None:
    model = jax.tree.map(jnp.zeros_like, sm._init(jax.random.key(23), 26, 10))
    model["b2"] = jnp.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0])
    state = task.sample(jax.random.key(24), 1).initial
    state = state.at[:, 3:7].set(jnp.array([0.0, 0.0, 1.0, 1.0]) / jnp.sqrt(2.0))
    y = sm.model_step(model, state, ph.NEUTRAL[None], ph.NEUTRAL[None], jnp.ones((1, 5)))
    dv, dw = ph.DT * jnp.array([[0.0, 3.0, 0.0]]), ph.DT * jnp.array([[0.0, 30.0, 0.0]])
    c = (ph.TICKS + 1) / (2 * ph.TICKS)
    np.testing.assert_allclose(y[:, 7:10], state[:, 7:10] + dv, atol=1e-6)
    np.testing.assert_allclose(y[:, 10:13], dw, atol=1e-6)
    np.testing.assert_allclose(
        y[:, :3], state[:, :3] + ph.DT * (state[:, 7:10] + c * dv), atol=1e-6
    )
    np.testing.assert_allclose(y[:, 3:7], ph.integrate(state[:, 3:7], ph.DT * c * dw), atol=1e-6)
    np.testing.assert_allclose(y[:, 13:], state[:, 13:] + jnp.array([1000, 0, -1000, 0]))


def test_supertrack_warmup_then_tracking_without_critic() -> None:
    args = _args()
    args.method = "supertrack"
    policy = net.init_rate(jax.random.key(31))
    carry, advance, names = sm.make_step(args, policy)
    assert carry[2]["w2"].shape[-1] == 10
    assert carry[4:6] == (None, None)
    assert "critic_loss" not in names and "terminal_value" not in names
    step = jax.jit(advance)
    s = task.sample(jax.random.key(32), args.batch, max_roll=40.0)
    first, metrics = step(carry, s, jax.random.key(33))
    assert metrics.shape == (len(names),) and np.isfinite(metrics).all()
    np.testing.assert_array_equal(first[0]["rate_w"], policy["rate_w"])
    assert not np.array_equal(first[2]["w2"], carry[2]["w2"])
    second, metrics = step(first, s, jax.random.key(34))
    assert second[4:6] == (None, None)
    assert metrics[names.index("actor_active")] == 1 and metrics[names.index("gradient_norm")] > 0
    assert not np.array_equal(second[0]["rate_w"], policy["rate_w"])
