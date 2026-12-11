"""Numerical boundary checks for PPO and replay, independent of optimization success."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from racing.config import Config
from racing.networks import norm_init
from racing.ppo import (
    PPO,
    finite_step,
    gae,
    initialize_policy,
    initialize_value,
    log_probability,
    optimizer,
)
from racing.replay import create_replay, sample_windows


def test_time_limit_bootstraps_but_stops_gae_recursion():
    rewards = jnp.array([[1.0], [99.0]])
    zeros = jnp.zeros_like(rewards)
    terminated = jnp.array([[False], [True]])
    truncated = jnp.array([[True], [False]])
    advantage, _ = gae(rewards, zeros, jnp.array([[10.0], [0.0]]), terminated, truncated, 0.9, 0.95)
    np.testing.assert_allclose(advantage[:, 0], [10.0, 99.0])


def test_true_terminal_does_not_bootstrap():
    adv, _ = gae(
        jnp.array([[2.0]]),
        jnp.array([[1.0]]),
        jnp.array([[100.0]]),
        jnp.array([[True]]),
        jnp.array([[False]]),
        0.99,
        0.95,
    )
    np.testing.assert_allclose(adv, [[1.0]])


def test_squashed_density_is_finite_and_has_correct_mean_gradient():
    z = jnp.array([[0.0, 1.0, -4.0, 15.0]])
    mean = jnp.zeros_like(z)
    ls = jnp.full((4,), -0.7)
    grad = jax.grad(lambda m: log_probability(z, m, ls).sum())(mean)
    np.testing.assert_allclose(grad, z / jnp.exp(2 * ls), rtol=1e-5)
    assert jnp.isfinite(log_probability(z, mean, ls)).all()


def test_replay_mask_preserves_terminal_and_stops_cross_reset():
    replay = create_replay(4, 1)
    replay = replay.replace(
        size=jnp.array(4), cursor=jnp.array(0), done=jnp.array([[False], [True], [False], [False]])
    )
    b = sample_windows(replay, jax.random.PRNGKey(0), 3, 4)
    np.testing.assert_array_equal(b["mask"], [[1, 1, 0, 0]] * 3)


@pytest.mark.parametrize("bad_gradient", (False, True))
def test_finite_step_preserves_entire_state_on_invalid_loss_or_gradient(bad_gradient):
    cfg = replace(Config(), actor_hidden=())
    actor = initialize_policy(cfg, jax.random.PRNGKey(0))
    gradients = jax.tree.map(
        lambda value: jnp.full_like(value, jnp.nan if bad_gradient else 1.0), actor.params
    )
    loss = jnp.array(1.0 if bad_gradient else jnp.nan)
    result, _, finite = jax.jit(
        lambda state, gradient: finite_step(
            state, gradient, loss, optimizer(cfg.actor_lr, cfg.grad_clip)
        )
    )(actor, gradients)
    assert not bool(finite)
    for previous, current in zip(jax.tree.leaves(actor), jax.tree.leaves(result), strict=True):
        np.testing.assert_array_equal(previous, current)


@pytest.mark.parametrize("invalid_reward", (False, True))
def test_ppo_reports_finite_status_and_never_mutates_state_with_nan_targets(invalid_reward):
    cfg = replace(Config(), actor_hidden=(), critic_hidden=(), ppo_epochs=2, ppo_minibatches=2)
    actor = initialize_policy(cfg, jax.random.PRNGKey(0))
    value = initialize_value(cfg, jax.random.PRNGKey(1))
    zeros = jnp.zeros((2, 2))
    actions = jnp.zeros((2, 2, 4))
    reward = jnp.full((2, 2), jnp.nan) if invalid_reward else jnp.array([[1.0, 2.0], [3.0, 4.0]])
    rollout = {
        "obs": jnp.zeros((2, 2, 77)),
        "next_obs": jnp.zeros((2, 2, 77)),
        "z": actions,
        "logp": log_probability(actions, actions, actor.params["log_std"]),
        "reward": reward,
        "bootstrap_terminal": zeros.astype(bool),
        "truncated": zeros.astype(bool),
    }
    learner = PPO(cfg, None)
    updated_actor, updated_value, metrics = jax.jit(learner.update)(
        actor, value, norm_init(77), rollout, jax.random.PRNGKey(3)
    )
    assert bool(metrics["actor_update_finite"]) == (not invalid_reward)
    assert bool(metrics["value_update_finite"]) == (not invalid_reward)
    if invalid_reward:
        for previous, current in zip(
            jax.tree.leaves((actor, value)),
            jax.tree.leaves((updated_actor, updated_value)),
            strict=True,
        ):
            np.testing.assert_array_equal(previous, current)
        assert jnp.isnan(metrics["actor_loss"])
        assert jnp.isnan(metrics["value_loss"])
    else:
        assert all(jnp.isfinite(value).all() for value in jax.tree.leaves(metrics))
