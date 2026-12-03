"""Independent APPO math and compiled learner/optimizer safety checks."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct

from crazyflow.tof.appo import APPOBatch, clipped_appo_ratio, make_learner, vtrace_targets
from crazyflow.tof.policy import gaussian_logprob
from crazyflow.tof.runtime import make_collector
from crazyflow.tof.train import Transition, make_agent, make_rollout


def test_vtrace_hand_calculation_corrects_lag_without_crossing_resets() -> None:
    result = vtrace_targets(
        jnp.array([[1.0], [2.0], [100.0]]),
        jnp.array([[0.2], [0.4], [10.0]]),
        jnp.array([[0.4], [999.0], [20.0]]),
        jnp.array([[False], [True], [False]]),
        jnp.log(jnp.array([[0.5], [2.0], [0.25]])),
        jnp.zeros((3, 1)),
        gamma=0.9,
    )
    np.testing.assert_allclose(result.values[:, 0], [1.5, 2.0, 37.0], rtol=2e-6)
    np.testing.assert_allclose(result.advantages[:, 0], [1.3, 1.6, 27.0], rtol=2e-6)
    np.testing.assert_allclose(result.rho[:, 0], [0.5, 2.0, 0.25], rtol=2e-6)


def test_on_policy_vtrace_matches_discounted_returns_with_bootstrap() -> None:
    rewards = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    done = np.array([[False, False], [True, False], [False, False]])
    values = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32)
    next_values = np.concatenate((values[1:], [[7.0, 8.0]]), axis=0)
    expected = np.empty_like(rewards)
    carry = next_values[-1]
    for t in range(2, -1, -1):
        carry = rewards[t] + 0.9 * (~done[t]) * carry
        expected[t] = carry
    result = vtrace_targets(
        *map(jnp.asarray, (rewards, values, next_values, done)),
        jnp.zeros((3, 2)),
        jnp.zeros((3, 2)),
        gamma=0.9,
    )
    np.testing.assert_allclose(result.values, expected, rtol=2e-6)
    np.testing.assert_allclose(result.advantages, expected - values, rtol=2e-6)


def test_terminal_bootstrap_can_be_retained_without_cross_episode_recursion() -> None:
    result = vtrace_targets(
        jnp.array([[1.0], [100.0]]),
        jnp.zeros((2, 1)),
        jnp.array([[5.0], [10.0]]),
        jnp.array([[True], [False]]),
        jnp.zeros((2, 1)),
        jnp.zeros((2, 1)),
        bootstrap_mask=jnp.ones((2, 1)),
        gamma=0.9,
    )
    np.testing.assert_allclose(result.values[:, 0], [5.5, 109.0])
    np.testing.assert_allclose(result.advantages[:, 0], [5.5, 109.0])


def test_vtrace_targets_have_no_gradient_path_into_reference_network() -> None:
    def objective(value: jax.Array) -> jax.Array:
        result = vtrace_targets(
            jnp.ones((2, 1)), value, value + 1, jnp.zeros((2, 1), bool), value, jnp.zeros((2, 1))
        )
        return result.values.sum() + result.advantages.sum()

    np.testing.assert_array_equal(jax.grad(objective)(jnp.zeros((2, 1))), np.zeros((2, 1)))


def test_impact_ratio_uses_maximum_density_and_only_current_policy_gradients() -> None:
    current = jnp.log(jnp.array([0.2, 0.2, 0.8]))
    reference = jnp.log(jnp.array([0.4, 0.1, 0.2]))
    behavior = jnp.log(jnp.array([0.1, 0.4, 0.4]))
    np.testing.assert_allclose(clipped_appo_ratio(current, reference, behavior), [0.5, 0.5, 2.0])
    gradients = jax.grad(lambda *args: clipped_appo_ratio(*args).sum(), argnums=(0, 1, 2))(
        current, reference, behavior
    )
    np.testing.assert_allclose(gradients[0], [0.5, 0.5, 2.0])
    np.testing.assert_array_equal(gradients[1], np.zeros(3))
    np.testing.assert_array_equal(gradients[2], np.zeros(3))


def test_importance_caps_are_finite_for_extreme_finite_logprob_ratios() -> None:
    result = vtrace_targets(
        jnp.ones((2, 1)),
        jnp.zeros((2, 1)),
        jnp.zeros((2, 1)),
        jnp.ones((2, 1), bool),
        jnp.array([[1e6], [-1e6]]),
        jnp.zeros((2, 1)),
    )
    assert all(np.isfinite(x).all() for x in result)
    np.testing.assert_array_equal(result.values[:, 0], [1.0, 0.0])


def _fixture(**overrides: Any) -> tuple[Any, Any, APPOBatch, dict[str, Any]]:
    cfg = {
        "hidden_dims": [4],
        "ppo_variant": "rsl_reference",
        "normalization_timing": "online",
        "num_minibatches": 1,
        "update_epochs": 1,
        "learning_rate": 5e-4,
        "gamma": 0.0,
        "entropy_coef": 0.0,
        "desired_kl": 0.0,
        "action_std_min": 0.1,
        "action_std_max": 1.0,
        **overrides,
    }
    agent, actor, critic = make_agent(13, 2, 3, cfg)
    params = {
        **agent.train.params,
        "actor": jax.tree.map(jnp.zeros_like, agent.train.params["actor"]),
        "critic": jax.tree.map(jnp.zeros_like, agent.train.params["critic"]),
    }
    agent = agent.replace(train=agent.train.replace(params=params))
    obs, critic_obs = jnp.zeros((2, 2, 2)), jnp.zeros((2, 2, 3))
    actions, means = jnp.zeros((2, 2, 4)), jnp.zeros((2, 2, 4))
    logprob = gaussian_logprob(means, jnp.zeros(4), actions)
    transition = Transition(
        obs,
        critic_obs,
        actions,
        logprob,
        jnp.zeros((2, 2)),
        jnp.ones((2, 2)),
        jnp.zeros((2, 2), bool),
        jnp.zeros((2, 2)),
        means,
        next_critic_obs=critic_obs,
        timeout=jnp.zeros((2, 2), bool),
    )
    batch = APPOBatch(
        transition,
        jnp.zeros(4),
        jnp.array(0, jnp.int32),
        agent.actor_norm,
        agent.critic_norm,
        agent.actor_norm.update(jnp.ones((4, 2))),
        agent.critic_norm.update(jnp.ones((4, 3))),
    )
    return agent, make_learner(actor, critic, cfg), batch, cfg


def _assert_identical(actual: Any, expected: Any) -> None:
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)


def test_compiled_learner_updates_real_adam_and_adopts_actor_owned_moments() -> None:
    agent, learner, batch, _ = _fixture()
    before = jax.tree.map(np.array, agent)
    result, metrics = learner(agent, batch, jnp.array(0))
    assert bool(metrics["appo_accepted"])
    assert int(metrics["appo_optimizer_steps"]) == 1
    assert int(result.train.step) == 1
    np.testing.assert_allclose(
        result.train.params["critic"]["params"]["layer_1"]["bias"], [5e-4], rtol=3e-5
    )
    _assert_identical(result.actor_norm, batch.next_actor_norm)
    _assert_identical(result.critic_norm, batch.next_critic_norm)
    # A published behavior policy can remain alive concurrently with this
    # learner call; no donation or in-place modification invalidates its arrays.
    _assert_identical(agent, before)
    np.testing.assert_allclose(metrics["appo_effective_sample_fraction"], 1.0)


@pytest.mark.parametrize("version", [-1, 3])
def test_future_and_excessively_stale_batches_leave_entire_learner_unchanged(version: int) -> None:
    agent, learner, batch, _ = _fixture(appo_max_policy_lag=2)
    result, metrics = learner(agent, batch, jnp.array(version))
    _assert_identical(result, agent)
    assert not bool(metrics["appo_accepted"])
    assert bool(metrics["appo_dropped_lag"])
    assert int(metrics["appo_optimizer_steps"]) == 0


def test_lag_inside_budget_is_corrected_and_accepted() -> None:
    agent, learner, batch, _ = _fixture(appo_max_policy_lag=2)
    result, metrics = learner(agent, batch, jnp.array(2))
    assert bool(metrics["appo_accepted"])
    assert int(result.train.step) == 1
    assert int(metrics["appo_policy_lag"]) == 2


@pytest.mark.parametrize("field", ["rewards", "logprob", "next_critic_obs"])
def test_nonfinite_batch_is_rejected_before_optimizer_or_norm_mutation(field: str) -> None:
    agent, learner, batch, _ = _fixture()
    bad = getattr(batch.transitions, field).at[0, 0].set(jnp.nan)
    batch = batch.replace(transitions=batch.transitions._replace(**{field: bad}))
    result, metrics = learner(agent, batch, jnp.array(0))
    _assert_identical(result, agent)
    assert bool(metrics["appo_dropped_nonfinite"])
    assert not bool(metrics["appo_accepted"])


def test_nonfinite_adam_candidate_rolls_back_complete_batch_atomically() -> None:
    agent, learner, batch, _ = _fixture(update_epochs=2)
    # The rollout and policy are valid, but a corrupt optimizer must never
    # publish nonfinite new weights or advance any normalizer/RNG state.
    bad_state = jax.tree.map(
        lambda x: jnp.full_like(x, jnp.nan) if jnp.issubdtype(x.dtype, jnp.floating) else x,
        agent.train.opt_state,
    )
    agent = agent.replace(train=agent.train.replace(opt_state=bad_state))
    result, metrics = learner(agent, batch, jnp.array(0))
    _assert_identical(result, agent)
    assert bool(metrics["appo_dropped_nonfinite"])
    assert not bool(metrics["appo_accepted"])
    assert int(metrics["appo_optimizer_steps"]) == 0


def test_failure_after_one_finite_optimizer_step_rolls_back_prior_step_too() -> None:
    agent, learner, batch, _ = _fixture(update_epochs=2)

    def update(gradients: Any, count: jax.Array, _params: Any = None) -> tuple[Any, jax.Array]:
        factor = jnp.where(count == 0, -1.0, jnp.nan)
        return jax.tree.map(lambda x: x * factor, gradients), count + 1

    tx = optax.GradientTransformation(lambda _: jnp.array(0), update)
    agent = agent.replace(train=agent.train.replace(tx=tx, opt_state=tx.init(agent.train.params)))
    result, metrics = learner(agent, batch, jnp.array(0))
    _assert_identical(result, agent)
    assert bool(metrics["appo_dropped_nonfinite"])
    assert not bool(metrics["appo_accepted"])
    assert int(metrics["appo_optimizer_steps"]) == 0


@pytest.mark.parametrize("network", ["actor", "critic"])
def test_finite_weights_with_overflowing_final_inference_are_never_published(network: str) -> None:
    agent, learner, batch, _ = _fixture()

    def update(gradients: Any, count: jax.Array, _params: Any = None) -> tuple[Any, jax.Array]:
        changes = jax.tree.map(jnp.zeros_like, gradients)
        # All candidate weights remain finite, but actor KL or critic squared
        # error would overflow after this otherwise valid final optimizer step.
        bias = changes[network]["params"]["layer_1"]["bias"]
        changes[network]["params"]["layer_1"]["bias"] = jnp.full_like(bias, 6e23)
        return changes, count + 1

    tx = optax.GradientTransformation(lambda _: jnp.array(0), update)
    agent = agent.replace(train=agent.train.replace(tx=tx, opt_state=tx.init(agent.train.params)))
    result, metrics = learner(agent, batch, jnp.array(0))
    _assert_identical(result, agent)
    assert bool(metrics["appo_dropped_nonfinite"])
    assert not bool(metrics["appo_accepted"])
    assert int(metrics["appo_optimizer_steps"]) == 0
    assert all(np.isfinite(value).all() for value in jax.tree.leaves(metrics))


def _actor_shift_optimizer(agent: Any, shift: float, *, once: bool = False) -> Any:
    """Inject a finite actor update to test the publication budget independently of gradients."""

    def update(gradients: Any, count: jax.Array, _params: Any = None) -> tuple[Any, jax.Array]:
        changes = jax.tree.map(jnp.zeros_like, gradients)
        bias = changes["actor"]["params"]["layer_1"]["bias"]
        amount = jnp.where((count == 0) | ~jnp.asarray(once), shift, 0.0)
        changes["actor"]["params"]["layer_1"]["bias"] = jnp.full_like(bias, amount)
        return changes, count + 1

    tx = optax.GradientTransformation(lambda _: jnp.array(0), update)
    return agent.replace(train=agent.train.replace(tx=tx, opt_state=tx.init(agent.train.params)))


def test_finite_final_policy_over_kl_budget_rolls_back_entire_agent() -> None:
    agent, learner, batch, _ = _fixture(learning_rate=0.01, appo_max_update_kl=0.1)
    agent = _actor_shift_optimizer(agent, 100.0)
    result, metrics = learner(agent, batch, jnp.array(0))
    # Each Gaussian mean moves by1: actual full-batch KL=4*(1**2)/2=2.
    # Finite losses and a zero pre-update KL cannot authorize publication.
    assert float(metrics["appo_reference_kl"]) > 0.1
    assert not bool(metrics["appo_accepted"])
    _assert_identical(result, agent)


def test_minibatch_kl_stop_retains_rate_reduction_without_rolling_back_safe_steps() -> None:
    agent, _, batch, cfg = _fixture(
        learning_rate=0.01, desired_kl=0.01, num_minibatches=4, appo_max_update_kl=0.1
    )
    # Half the inputs see KL=.18 and half see0, so a minibatch can stop
    # optimization even though the committed full-population KL=.09 is safe.
    actor = SimpleNamespace(
        apply=lambda params, features: features[..., :1] * params["params"]["layer_1"]["bias"]
    )
    critic = SimpleNamespace(apply=lambda params, features: jnp.zeros((*features.shape[:-1], 1)))
    batch = batch.replace(
        transitions=batch.transitions._replace(
            obs=jnp.array([[[0.0, 0.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]])
        )
    )
    agent = _actor_shift_optimizer(agent, 30.0, once=True)
    result, metrics = make_learner(actor, critic, cfg)(agent, batch, jnp.array(0))
    assert bool(metrics["appo_accepted"]) and bool(metrics["appo_kl_stopped"])
    np.testing.assert_allclose(metrics["appo_reference_kl"], 0.09, rtol=1e-5)
    assert 0 < int(metrics["appo_optimizer_steps"]) < 4
    np.testing.assert_allclose(result.lr, agent.lr / 1.5, rtol=1e-6)


def test_first_step_roundoff_kl_cannot_raise_learning_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    from crazyflow.tof import appo

    agent, learner, batch, _ = _fixture(desired_kl=0.01)
    # Reproduce the tiny positive self-KL seen at the first minibatch in the
    # failed real trace. No learner parameter has changed at this point.
    monkeypatch.setattr(
        appo, "_gaussian_kl_per_sample", lambda old_mean, *_: jnp.full(old_mean.shape[:-1], 3e-8)
    )
    result, metrics = learner(agent, batch, jnp.array(0))
    assert bool(metrics["appo_accepted"])
    np.testing.assert_array_equal(result.lr, agent.lr)


def test_retry_rate_cap_bounds_every_minibatch_including_adaptive_growth() -> None:
    agent, learner, batch, _ = _fixture(desired_kl=0.01, update_epochs=5)
    agent = _actor_shift_optimizer(agent, 1.0)
    cap = jnp.array(6e-4)
    result, metrics = learner(agent, batch, jnp.array(0), cap)
    assert bool(metrics["appo_accepted"])
    np.testing.assert_allclose(result.lr, cap)
    assert float(metrics["appo_reference_kl"]) <= 0.1


def test_kl_rejection_has_a_bounded_rate_path_to_a_safe_atomic_commit() -> None:
    agent, learner, batch, _ = _fixture(learning_rate=0.01, appo_max_update_kl=0.1)
    agent = _actor_shift_optimizer(agent, 100.0)
    rate = float(agent.lr)
    rejected = 0
    while True:
        attempted = agent.replace(lr=jnp.asarray(rate, agent.lr.dtype))
        result, metrics = learner(attempted, batch, jnp.array(0), jnp.asarray(rate))
        if bool(metrics["appo_accepted"]):
            break
        _assert_identical(result, attempted)
        assert bool(metrics["appo_dropped_update_kl"])
        assert not bool(metrics["appo_dropped_nonfinite"])
        assert int(metrics["appo_optimizer_steps"]) == 0
        next_rate = float(metrics["appo_retry_learning_rate"])
        assert next_rate < rate
        rate = next_rate
        rejected += 1
        assert rejected < 10
    assert rejected == 3
    assert int(result.train.step) == 1
    assert float(metrics["appo_reference_kl"]) <= 0.1
    assert float(result.lr) <= rate
    _assert_identical(result.actor_norm, batch.next_actor_norm)
    _assert_identical(result.critic_norm, batch.next_critic_norm)


@pytest.mark.parametrize("cap", [float("nan"), 0.0, -1.0, 1e-6, 0.02])
def test_invalid_dynamic_rate_cap_cannot_mutate_the_agent(cap: float) -> None:
    agent, learner, batch, _ = _fixture()
    result, metrics = learner(agent, batch, jnp.array(0), jnp.asarray(cap))
    _assert_identical(result, agent)
    assert not bool(metrics["appo_accepted"])
    assert all(np.isfinite(value).all() for value in jax.tree.leaves(metrics))


def test_online_batch_inputs_are_never_normalized_again_by_stale_metadata() -> None:
    agent, learner, batch, _ = _fixture()
    expected, _ = learner(agent, batch, jnp.array(0))
    shifted_batch = batch.replace(
        actor_norm=batch.actor_norm.replace(mean=jnp.full((2,), 100.0), count=jnp.array(1.0)),
        critic_norm=batch.critic_norm.replace(mean=jnp.full((3,), 100.0), count=jnp.array(1.0)),
    )
    actual, _ = learner(agent, shifted_batch, jnp.array(0))
    _assert_identical(actual.train, expected.train)


def test_old_normalizer_statistics_cannot_regress_a_newer_learner_snapshot() -> None:
    agent, learner, batch, _ = _fixture()
    agent = agent.replace(
        actor_norm=agent.actor_norm.replace(count=jnp.array(10.0)),
        critic_norm=agent.critic_norm.replace(count=jnp.array(10.0)),
    )
    result, metrics = learner(agent, batch, jnp.array(0))
    _assert_identical(result, agent)
    assert not bool(metrics["appo_accepted"])


def test_distribution_guard_rejects_severely_shifted_behavior_even_with_small_version_lag() -> None:
    agent, learner, batch, _ = _fixture(appo_max_behavior_kl=0.01)
    means = jnp.ones_like(batch.transitions.means)
    logprob = gaussian_logprob(means, batch.behavior_logstd, batch.transitions.actions)
    batch = batch.replace(transitions=batch.transitions._replace(means=means, logprob=logprob))
    result, metrics = learner(agent, batch, jnp.array(0))
    _assert_identical(result, agent)
    assert bool(metrics["appo_dropped_behavior_kl"])
    np.testing.assert_allclose(metrics["appo_behavior_reference_kl"], 2.0)


@pytest.mark.parametrize("corrupt", ["logprob", "means", "actions", "std"])
def test_behavior_gaussian_metadata_must_reproduce_stored_action_logprobs(corrupt: str) -> None:
    agent, learner, batch, _ = _fixture()
    if corrupt == "std":
        batch = batch.replace(behavior_logstd=batch.behavior_logstd + 0.1)
    else:
        field = "logprob" if corrupt == "logprob" else corrupt
        perturbation = 0.01 if corrupt == "logprob" else 0.5
        value = getattr(batch.transitions, field).at[0, 0].add(perturbation)
        batch = batch.replace(transitions=batch.transitions._replace(**{field: value}))
    result, metrics = learner(agent, batch, jnp.array(0))
    _assert_identical(result, agent)
    assert bool(metrics["appo_dropped_behavior_logprob"])
    assert not bool(metrics["appo_accepted"])
    assert float(metrics["appo_behavior_logprob_error"]) > 1e-3


def test_behavior_gaussian_consistency_tolerates_configured_float_roundoff() -> None:
    agent, learner, batch, _ = _fixture(appo_max_logprob_error=1e-3)
    batch = batch.replace(
        transitions=batch.transitions._replace(logprob=batch.transitions.logprob + 1e-4)
    )
    _, metrics = learner(agent, batch, jnp.array(0))
    assert bool(metrics["appo_accepted"])
    assert not bool(metrics["appo_dropped_behavior_logprob"])
    np.testing.assert_allclose(metrics["appo_behavior_logprob_error"], 1e-4, atol=2e-7)


def test_packed_final_bootstrap_matches_full_bootstrap_features() -> None:
    agent, learner, batch, _ = _fixture(gamma=0.9)
    full = learner(agent, batch, jnp.array(0))
    packed = batch.replace(
        transitions=batch.transitions._replace(
            next_critic_obs=batch.transitions.next_critic_obs[-1:]
        )
    )
    actual = learner(agent, packed, jnp.array(0))
    _assert_identical(actual, full)


def test_behavior_next_values_can_be_omitted_without_changing_learning() -> None:
    agent, learner, batch, _ = _fixture(gamma=0.9)
    expected = learner(agent, batch, jnp.array(0))
    no_behavior_bootstrap = batch.replace(transitions=batch.transitions._replace(next_values=None))
    actual = learner(agent, no_behavior_bootstrap, jnp.array(0))
    _assert_identical(actual, expected)


@struct.dataclass
class ChangingState:
    """Distinct real/reset observations exercise time-varying online moments."""

    obs: jax.Array
    critic_obs: jax.Array
    steps: jax.Array


class ChangingObservationEnv:
    """Toy transitions that distinguish post-reset from terminal critic inputs."""

    num_envs = 2

    def step(self, state: ChangingState, _actions: jax.Array) -> tuple[ChangingState, Any]:
        """Advance distinct terminal and post-reset observations deterministically."""
        steps = state.steps + 1
        done = jnp.stack((steps % 2 == 0, steps % 3 == 0))
        terminated = done & (steps % 3 == 0)
        obs = state.obs + jnp.array([0.3, 1.0])
        critic_obs = state.critic_obs + jnp.array([1.0, 2.0, 3.0])
        next_state = ChangingState(
            jnp.where(done[:, None], -2 * obs, obs),
            jnp.where(done[:, None], -2 * critic_obs, critic_obs),
            steps,
        )
        return next_state, SimpleNamespace(
            reward=jnp.array([0.3, -0.2]) + 0.1 * steps,
            done=done,
            terminated=terminated,
            truncated=done & ~terminated,
            success=jnp.zeros(2, bool),
            collision=terminated,
            episode_return=jnp.ones(2) * steps,
            episode_length=jnp.ones(2) * steps,
            terminal_critic_obs=critic_obs,
        )


def test_collector_packing_and_behavior_logprobs_preserve_online_reset_inputs() -> None:
    cfg = {
        "hidden_dims": [4],
        "ppo_variant": "rsl_reference",
        "normalization_timing": "online",
        "num_steps": 4,
        "num_minibatches": 2,
        "update_epochs": 2,
        "gamma": 0.9,
        "desired_kl": 0.0,
        "action_std_min": 0.1,
        "action_std_max": 1.0,
    }
    agent, actor, critic = make_agent(17, 2, 3, cfg)
    env = ChangingObservationEnv()
    state = ChangingState(
        jnp.array([[-1.0, 1.0], [2.0, 3.0]]),
        jnp.array([[-1.0, 1.0, 3.0], [2.0, 3.0, 4.0]]),
        jnp.array(0),
    )
    collected = make_rollout(env, actor, critic, cfg)(agent, state)
    transitions = collected.transitions
    # This equality includes the post-reset observations and the changing
    # statistics at every transition, rather than only a constant zero toy.
    np.testing.assert_array_equal(transitions.next_critic_obs[:-1], transitions.critic_obs[1:])
    inferred_means = actor.apply(agent.train.params["actor"], transitions.obs)
    np.testing.assert_allclose(inferred_means, transitions.means, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(
        gaussian_logprob(inferred_means, jnp.zeros(4), transitions.actions),
        transitions.logprob,
        rtol=2e-6,
    )
    packed, packed_state, packed_rng, _ = make_collector(env, actor, critic, cfg)(
        agent, state, jnp.array(0)
    )
    assert packed.transitions.next_critic_obs.shape == (1, 2, 3)
    np.testing.assert_allclose(packed_state.obs, collected.state.obs)
    np.testing.assert_array_equal(packed_rng, collected.rng)
    full = packed.replace(
        transitions=packed.transitions._replace(next_critic_obs=transitions.next_critic_obs)
    )
    learner = make_learner(actor, critic, cfg)
    expected, expected_metrics = learner(agent, full, jnp.array(0))
    actual, actual_metrics = learner(agent, packed, jnp.array(0))
    assert bool(actual_metrics["appo_accepted"])
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose(
        actual_metrics["appo_vtrace_target_mean"],
        expected_metrics["appo_vtrace_target_mean"],
        rtol=2e-6,
    )


def test_timeout_compensation_uses_reference_critic_not_stale_behavior_value() -> None:
    agent, learner, batch, _ = _fixture(gamma=0.9)
    params = agent.train.params
    critic_params = params["critic"]["params"]
    critic_params = {
        **critic_params,
        "layer_1": {**critic_params["layer_1"], "bias": jnp.array([2.0])},
    }
    agent = agent.replace(
        train=agent.train.replace(params={**params, "critic": {"params": critic_params}})
    )
    transition = batch.transitions._replace(
        rewards=jnp.ones((2, 2)),
        done=jnp.ones((2, 2), bool),
        timeout=jnp.ones((2, 2), bool),
        values=jnp.zeros((2, 2)),
    )
    _, metrics = learner(agent, batch.replace(transitions=transition), jnp.array(0))
    # Environment reward1 + gamma * reference-current value2 =2.8.
    np.testing.assert_allclose(metrics["appo_vtrace_target_mean"], 2.8, rtol=2e-6)
    np.testing.assert_allclose(metrics["appo_vtrace_advantage_mean"], 0.8, rtol=2e-6)


def test_missing_bootstrap_inputs_cannot_silently_use_behavior_critic_values() -> None:
    agent, learner, batch, _ = _fixture()
    batch = batch.replace(transitions=batch.transitions._replace(next_critic_obs=None))
    with pytest.raises(ValueError, match="next_critic_obs"):
        learner(agent, batch, jnp.array(0))


@pytest.mark.parametrize(
    "overrides",
    [
        {"appo_vtrace_lambda": 1.1},
        {"appo_c_clip": 2.0},
        {"appo_max_policy_lag": -1},
        {"appo_rho_clip": float("nan")},
        {"appo_min_learning_rate": 0.1, "appo_max_learning_rate": 0.01},
        {"appo_max_logprob_error": 0.0},
    ],
)
def test_invalid_algorithm_configuration_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="APPO"):
        _fixture(**overrides)
