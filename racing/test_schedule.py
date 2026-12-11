"""Outer-iteration LR schedules without changing archived Adam state schemas."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import racing.ppo as ppo_module
from racing.config import Config, actor_learning_rate, load_config
from racing.differentiable import DifferentiableLearner
from racing.networks import norm_init
from racing.ppo import PPO, PolicyState, finite_step, initialize_policy, initialize_value, optimizer


def assert_same_tree(left, right):
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for old, new in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        np.testing.assert_array_equal(old, new)


def test_constant_default_preserves_legacy_configuration_schema():
    cfg = Config()
    assert cfg.actor_lr_final is None
    legacy = cfg.dictionary()
    assert "actor_lr_final" not in legacy
    assert Config(**legacy).dictionary() == legacy
    for iteration in (1, 256, 512):
        assert actor_learning_rate(cfg, iteration) == cfg.actor_lr


def test_cosine_uses_outer_iteration_endpoints_and_decreases_monotonically():
    cfg = replace(Config(), actor_lr=3e-4, actor_lr_final=3e-5, iterations=512)
    values = np.asarray([actor_learning_rate(cfg, i) for i in range(1, 513)])
    assert actor_learning_rate(cfg, 1) == cfg.actor_lr
    assert actor_learning_rate(cfg, 512) == cfg.actor_lr_final
    assert np.all(np.diff(values) <= 0)
    assert cfg.dictionary()["actor_lr_final"] == 3e-5
    short = replace(cfg, iterations=5)
    np.testing.assert_allclose(
        actor_learning_rate(short, 3), (short.actor_lr + short.actor_lr_final) / 2, rtol=1e-6
    )


def test_cosine_can_finish_at_exact_zero():
    cfg = replace(Config(), actor_lr_final=0.0)
    assert actor_learning_rate(cfg, cfg.iterations) == 0.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"actor_lr": 0.0},
        {"actor_lr": -1e-4},
        {"actor_lr_final": -1e-5},
        {"actor_lr": 1e-4, "actor_lr_final": 2e-4},
    ],
)
def test_invalid_actor_learning_rate_configuration_is_rejected(overrides):
    with pytest.raises(ValueError):
        load_config(**overrides)


@pytest.mark.parametrize("apply", (finite_step, DifferentiableLearner._apply_finite))
def test_scaled_adam_updates_preserve_moments_and_legacy_default(apply):
    opt = optimizer(0.03, 1.0)
    params = {"weights": jnp.zeros(2)}
    initial = PolicyState(params, opt.init(params))
    gradient = {"weights": jnp.array([0.6, -0.8])}
    loss = jnp.array(1.0)
    default, _, default_finite = apply(initial, gradient, loss, opt)
    explicit, _, explicit_finite = apply(initial, gradient, loss, opt, learning_rate_scale=1.0)
    assert_same_tree(default, explicit)
    # Use the same executable and a dynamic scale so compiler fusion differences
    # between eager and compiled Adam cannot masquerade as a schedule defect.
    compiled = jax.jit(
        lambda state, scale: apply(state, gradient, loss, opt, learning_rate_scale=scale)
    )
    full, _, full_finite = compiled(initial, jnp.array(1.0))
    zero, _, zero_finite = compiled(initial, jnp.array(0.0))
    quarter, _, quarter_finite = compiled(initial, jnp.array(0.25))
    assert all(bool(flag) for flag in (default_finite, full_finite, zero_finite, quarter_finite))
    assert bool(explicit_finite)
    assert_same_tree(zero.params, initial.params)
    # Scaling the final update must not scale/erase the adaptive moments.
    assert_same_tree(zero.opt_state, full.opt_state)
    assert_same_tree(quarter.opt_state, full.opt_state)
    assert any(
        not np.array_equal(old, new)
        for old, new in zip(
            jax.tree.leaves(initial.opt_state), jax.tree.leaves(zero.opt_state), strict=True
        )
    )
    assert any(
        np.asarray(leaf).shape == (2,) and np.any(np.asarray(leaf) != 0)
        for leaf in jax.tree.leaves(zero.opt_state)
    )
    # Zero initial parameters avoid subtraction cancellation: a binary quarter
    # multiplier must give exactly one quarter of the same Adam update.
    np.testing.assert_array_equal(quarter.params["weights"], full.params["weights"] * 0.25)


def ppo_inputs():
    cfg = replace(Config(), actor_hidden=(), critic_hidden=(), ppo_epochs=4, ppo_minibatches=4)
    actor = initialize_policy(cfg, jax.random.PRNGKey(0))
    value = initialize_value(cfg, jax.random.PRNGKey(1))
    z = jnp.zeros((4, 2, 4))
    rollout = {
        "obs": jnp.zeros((4, 2, 77)),
        "next_obs": jnp.zeros((4, 2, 77)),
        "z": z,
        "logp": ppo_module.log_probability(z, z, actor.params["log_std"]),
        "reward": jnp.arange(8, dtype=jnp.float32).reshape(4, 2) + 1,
        "bootstrap_terminal": jnp.zeros((4, 2), bool),
        "truncated": jnp.zeros((4, 2), bool),
    }
    return cfg, actor, value, norm_init(77), rollout, jax.random.PRNGKey(2)


def test_ppo_optional_scale_default_is_backward_compatible():
    cfg, actor, value, norm, rollout, key = ppo_inputs()
    learner = PPO(cfg, None)
    default = learner.update(actor, value, norm, rollout, key)
    explicit = learner.update(actor, value, norm, rollout, key, actor_lr_scale=1.0)
    assert_same_tree(default, explicit)


def test_ppo_uses_one_external_scale_for_all_sixteen_minibatches(monkeypatch):
    cfg, actor, value, norm, rollout, key = ppo_inputs()
    original = ppo_module.finite_step
    expected = 0.25

    def checked_step(state, gradients, loss, opt, learning_rate_scale=1.0):
        result, grad_norm, finite = original(
            state, gradients, loss, opt, learning_rate_scale=learning_rate_scale
        )
        required = expected if isinstance(state, PolicyState) else 1.0
        # PPO aggregates every minibatch's finite flag with all(). If any actor
        # step uses an inner-minibatch schedule, this assertion will fail.
        finite = finite & (learning_rate_scale == required)
        return result, grad_norm, finite

    monkeypatch.setattr(ppo_module, "finite_step", checked_step)
    updated, _, metrics = PPO(cfg, None).update(
        actor, value, norm, rollout, key, actor_lr_scale=expected
    )
    assert bool(metrics["actor_update_finite"])
    assert bool(metrics["value_update_finite"])
    counts = [
        int(leaf)
        for leaf in jax.tree.leaves(updated.opt_state)
        if np.asarray(leaf).shape == () and np.issubdtype(np.asarray(leaf).dtype, np.integer)
    ]
    assert counts == [cfg.ppo_epochs * cfg.ppo_minibatches]
