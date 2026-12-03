"""Online actor moments and immutable APPO feature batches, without drone physics.

Sampler restoration is checked independently from APPO learner optimization;
no synchronous PPO training loop is reconstructed for these tests.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization, struct

from crazyflow.tof.appo import APPOBatch, make_learner
from crazyflow.tof.train import (
    exploration_logstd,
    invariant_training_config,
    make_agent,
    make_rollout,
    normalization_timing,
)

if TYPE_CHECKING:
    from pathlib import Path


@struct.dataclass
class ObservationState:
    """Toy observations distinguish each step and autoreset from terminal data."""

    obs: jax.Array
    critic_obs: jax.Array
    step: jax.Array


class ObservationEnv:
    """Return shifting raw observations, with an optional first-world terminal."""

    num_envs = 2

    def __init__(self, *, timeout_step: int = -1, terminated_step: int = -1) -> None:
        """Select an optional timeout or true terminal without changing raw data."""
        self.timeout_step = timeout_step
        self.terminated_step = terminated_step

    @staticmethod
    def reset() -> ObservationState:
        """Start with deliberately nonzero, uncalibrated features."""
        return ObservationState(
            jnp.array([[2.0, 8.0], [6.0, 16.0]]),
            jnp.array([[1.0, 4.0, 8.0], [3.0, 10.0, 20.0]]),
            jnp.array(0),
        )

    def step(self, state: ObservationState, _action: jax.Array) -> tuple[ObservationState, Any]:
        """Return reset features far from the pre-reset terminal observation."""
        step = state.step + 1
        first_world = jnp.array([True, False])
        terminated = first_world & (step == self.terminated_step)
        done = terminated | (first_world & (step == self.timeout_step))
        obs = jnp.array([[2.0, 8.0], [6.0, 16.0]]) + step * jnp.array([5.0, -2.0])
        terminal_critic = jnp.array([[1.0, 4.0, 8.0], [3.0, 10.0, 20.0]]) + step * jnp.array(
            [10.0, -3.0, 2.0]
        )
        returned_obs = jnp.where(done[:, None], obs + 500, obs)
        returned_critic = jnp.where(done[:, None], terminal_critic + 1000, terminal_critic)
        return ObservationState(returned_obs, returned_critic, step), SimpleNamespace(
            reward=jnp.array([1.0, 2.0]) + step * 0.1,
            done=done,
            terminated=terminated,
            success=terminated,
            collision=jnp.zeros(2, dtype=bool),
            episode_return=jnp.array([1.0, 2.0]),
            episode_length=jnp.full(2, step),
            terminal_critic_obs=terminal_critic,
        )


def config(timing: str = "online", until: int | None = 100_000_000) -> dict[str, Any]:
    """Use one linear minibatch so pre-update likelihood and value are observable."""
    return {
        "ppo_variant": "rsl_aligned",
        "normalization_timing": timing,
        "normalization_until": until,
        "hidden_dims": [],
        "num_steps": 4,
        "num_minibatches": 1,
        "update_epochs": 1,
        "learning_rate": 0.0,
        "gamma": 0.0,
        "entropy_coef": 0.0,
    }


def linear_agent(cfg: dict[str, Any]) -> tuple[Any, Any, Any]:
    """Use interpretable nonzero actor and critic maps with fresh statistics."""
    agent, actor, critic = make_agent(123, 2, 3, cfg)
    params = {
        "actor": {
            "params": {
                "layer_0": {
                    "kernel": jnp.array([[0.3, -0.2, 0.1, 0.4], [-0.1, 0.2, 0.5, -0.3]]),
                    "bias": jnp.array([0.1, -0.2, 0.3, -0.4]),
                }
            }
        },
        "critic": {
            "params": {
                "layer_0": {"kernel": jnp.array([[0.25], [-0.1], [0.2]]), "bias": jnp.array([0.15])}
            }
        },
        "logstd": jnp.array([-0.2, 0.1, -0.1, 0.3]),
    }
    return agent.replace(train=agent.train.replace(params=params)), actor, critic


def expected_features(
    env: ObservationEnv, horizon: int, until: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Compute population moments independently from retained raw sample rows."""
    state = env.reset()
    actor_samples, critic_samples = [], []
    actor_features, critic_features, next_values, rewards = [], [], [], []
    for _ in range(horizon):
        current = []
        for raw, samples in ((state.obs, actor_samples), (state.critic_obs, critic_samples)):
            values = np.asarray(raw)
            if samples:
                history = np.concatenate(samples)
                values = (values - history.mean(0)) / (history.std(0) + 0.01)
            current.append(values)
        actor_features.append(current[0])
        critic_features.append(current[1])
        state, info = env.step(state, jnp.zeros((2, 4)))
        if until is None or len(actor_samples) * env.num_envs < until:
            actor_samples.append(np.asarray(state.obs))
            critic_samples.append(np.asarray(state.critic_obs))
        history = np.concatenate(critic_samples)
        terminal_features = (np.asarray(info.terminal_critic_obs) - history.mean(0)) / (
            history.std(0) + 0.01
        )
        value = terminal_features @ np.array([0.25, -0.1, 0.2]) + 0.15
        next_values.append(np.where(np.asarray(info.terminated), 0, value))
        rewards.append(np.asarray(info.reward))
    return (
        np.stack(actor_features),
        np.stack(critic_features),
        np.stack(next_values),
        np.stack(rewards),
        actor_samples,
        critic_samples,
    )


@pytest.mark.parametrize("until", [None, 3, 100_000_000])
def test_online_stores_actual_sampling_features_and_old_likelihood(until: int | None) -> None:
    """Changing moments must never retroactively change PPO's stored features."""
    cfg = config(until=until)
    env = ObservationEnv()
    agent, actor, critic = linear_agent(cfg)
    rollout = jax.jit(make_rollout(env, actor, critic, cfg))(agent, env.reset())
    obs, critic_obs, next_values, _, actor_samples, critic_samples = expected_features(
        env, 4, until
    )
    transitions = rollout.transitions
    np.testing.assert_allclose(transitions.obs, obs, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(transitions.critic_obs, critic_obs, rtol=2e-6, atol=2e-6)
    # In particular, RSL's first action precedes any call to either normalizer.
    np.testing.assert_array_equal(transitions.obs[0], env.reset().obs)
    np.testing.assert_array_equal(transitions.critic_obs[0], env.reset().critic_obs)
    means = obs @ np.array([[0.3, -0.2, 0.1, 0.4], [-0.1, 0.2, 0.5, -0.3]])
    means += np.array([0.1, -0.2, 0.3, -0.4])
    np.testing.assert_allclose(transitions.means, means, rtol=2e-6, atol=2e-6)
    logstd = np.array([-0.2, 0.1, -0.1, 0.3])
    expected_logprob = -0.5 * np.sum(
        ((np.asarray(transitions.actions) - means) * np.exp(-logstd)) ** 2
        + 2 * logstd
        + np.log(2 * np.pi),
        axis=-1,
    )
    np.testing.assert_allclose(transitions.logprob, expected_logprob, rtol=3e-6, atol=2e-6)
    np.testing.assert_allclose(transitions.next_values, next_values, rtol=2e-6, atol=2e-6)
    # Returned nonterminal observations use exactly next step's critic moments.
    np.testing.assert_allclose(
        transitions.next_values[:-1], transitions.values[1:], rtol=2e-6, atol=2e-6
    )
    for actual, samples in (
        (rollout.actor_norm, actor_samples),
        (rollout.critic_norm, critic_samples),
    ):
        raw = np.concatenate(samples)
        assert float(actual.count) == len(raw)
        np.testing.assert_allclose(actual.mean, raw.mean(0), rtol=2e-6, atol=2e-6)
        np.testing.assert_allclose(actual.var, raw.var(0), rtol=2e-6, atol=2e-6)
    if until == 3:
        # Threshold crossing overshoots by one env batch, not a whole rollout.
        assert float(rollout.actor_norm.count) == 4


@pytest.mark.parametrize("kind", ["timeout", "terminated"])
def test_online_bootstrap_uses_pre_reset_terminal_but_counts_only_returned_obs(kind: str) -> None:
    """An autoreset observation changes moments without replacing terminal value."""
    cfg = config()
    env = ObservationEnv(**{f"{kind}_step": 1})
    agent, actor, critic = linear_agent(cfg)
    rollout = jax.jit(make_rollout(env, actor, critic, cfg))(agent, env.reset())
    _, _, next_values, _, actor_samples, critic_samples = expected_features(env, 4, 100_000_000)
    np.testing.assert_allclose(rollout.transitions.next_values, next_values, rtol=3e-6, atol=2e-6)
    assert float(rollout.actor_norm.count) == 8
    assert float(rollout.critic_norm.count) == 8
    np.testing.assert_allclose(rollout.actor_norm.mean, np.concatenate(actor_samples).mean(0))
    np.testing.assert_allclose(rollout.critic_norm.mean, np.concatenate(critic_samples).mean(0))
    if kind == "timeout":
        # The first world's next policy observation is its reset state, far from
        # the real terminal critic input. Bootstrapping that reset would be wrong.
        assert abs(float(rollout.transitions.next_values[0, 0])) > 0.05
        assert not np.isclose(
            float(rollout.transitions.next_values[0, 0]), float(rollout.transitions.values[1, 0])
        )
    else:
        assert float(rollout.transitions.next_values[0, 0]) == 0


def test_online_loss_reuses_features_without_second_normalization_or_counting() -> None:
    """With zero LR, APPO must score the stored inputs without counting replay again."""
    cfg = config(until=3)
    env = ObservationEnv()
    agent, actor, critic = linear_agent(cfg)
    _, critic_obs, _, rewards, actor_samples, critic_samples = expected_features(env, 4, 3)
    collected = jax.jit(make_rollout(env, actor, critic, cfg))(agent, env.reset())
    batch = APPOBatch(
        collected.transitions,
        exploration_logstd(agent.train.params),
        jnp.array(0),
        agent.actor_norm,
        agent.critic_norm,
        collected.actor_norm,
        collected.critic_norm,
    )
    learner = make_learner(actor, critic, cfg)
    agent, metrics = learner(agent, batch, jnp.array(0))
    assert bool(metrics["appo_accepted"])
    values = critic_obs @ np.array([0.25, -0.1, 0.2]) + 0.15
    expected_value_loss = np.mean((values - rewards) ** 2)
    np.testing.assert_allclose(metrics["losses"][1], expected_value_loss, rtol=3e-6)
    # APPO's analytic KL has no epsilon offset for identical distributions.
    np.testing.assert_allclose(metrics["losses"][3], 0, atol=1e-7)
    assert int(agent.train.step) == 1
    for actual, samples in ((agent.actor_norm, actor_samples), (agent.critic_norm, critic_samples)):
        assert float(actual.count) == 4
        np.testing.assert_allclose(actual.mean, np.concatenate(samples).mean(0), rtol=2e-6)


def test_rollout_default_keeps_initial_normalization_and_raw_observation_statistics() -> None:
    """Old timing counts pre-step raw observations once, not returned next states."""
    cfg = config("rollout")
    cfg.pop("normalization_timing")
    env = ObservationEnv()
    agent, actor, critic = linear_agent(cfg)
    rollout = jax.jit(make_rollout(env, actor, critic, cfg))(agent, env.reset())
    np.testing.assert_array_equal(rollout.transitions.obs[0], env.reset().obs)
    expected_mean = actor.apply(agent.train.params["actor"], env.reset().obs / 1.01)
    np.testing.assert_allclose(rollout.transitions.means[0], expected_mean, rtol=2e-6)
    assert float(rollout.actor_norm.count) == 0
    # Historical rollout timing remains readable for frozen-model contracts;
    # only the active online sampler advances moments while collecting.
    for actual, expected in zip(
        jax.tree.leaves(rollout.critic_norm), jax.tree.leaves(agent.critic_norm)
    ):
        np.testing.assert_array_equal(actual, expected)


def test_timing_canonicalization_preserves_old_resumes_and_rejects_online_mixup() -> None:
    """Missing timing means rollout for either legacy or aligned checkpoints."""
    for variant in ("legacy", "rsl_aligned"):
        old = {"ppo_variant": variant, "num_steps": 120}
        assert invariant_training_config(old) == invariant_training_config(
            {**old, "normalization_timing": "rollout"}
        )
        assert invariant_training_config(old) != invariant_training_config(
            {**old, "normalization_timing": "online"}
        )
    with pytest.raises(ValueError, match="normalization_timing"):
        normalization_timing({"normalization_timing": "unknown"})


def test_online_sampler_msgpack_restore_preserves_rng_and_moments_at_freeze_boundary(
    tmp_path: Path,
) -> None:
    """Actor-owned RNG and moments reproduce the next rollout without any learner loop."""
    cfg = config(until=9)
    env = ObservationEnv(timeout_step=2)
    agent, actor, critic = linear_agent(cfg)
    collect = jax.jit(make_rollout(env, actor, critic, cfg))
    first = collect(agent, env.reset())
    sampler = agent.replace(
        actor_norm=first.actor_norm, critic_norm=first.critic_norm, rng=first.rng
    )
    path = tmp_path / "sampler.msgpack"
    path.write_bytes(serialization.to_bytes((sampler, first.state)))
    template, _, _ = linear_agent(cfg)
    resumed, resumed_state = serialization.from_bytes((template, env.reset()), path.read_bytes())
    expected = collect(sampler, first.state)
    actual = collect(resumed, resumed_state)
    for actual_leaf, expected_leaf in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)
    assert float(actual.actor_norm.count) == 10
    assert float(actual.critic_norm.count) == 10
