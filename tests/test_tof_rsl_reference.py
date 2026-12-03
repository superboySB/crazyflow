"""Preserved action, sampling and export contracts from the RSL reference.

Exact synchronous PPO update/resume tests were removed with that trainer;
independent APPO update and safety oracles are in test_tof_appo.py.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from crazyflow.tof.policy import Moments, save_policy_pair
from crazyflow.tof.train import (
    exploration_logstd,
    invariant_training_config,
    make_agent,
    make_rollout,
    normalization_timing,
    ppo_semantics,
    randomize_initial_episode_lengths,
)

if TYPE_CHECKING:
    from pathlib import Path


@struct.dataclass
class ToyState:
    """A changing observation and episode counter, without simulated physics."""

    obs: jax.Array
    critic_obs: jax.Array
    steps: jax.Array


class ToyEnv:
    """Deterministic input stream with an optional first-world timeout."""

    num_envs = 2

    def __init__(self, timeout: bool = False) -> None:
        """Select whether the first step ends the first world's episode."""
        self.timeout = timeout

    @staticmethod
    def reset() -> ToyState:
        """Provide nonzero raw inputs before any online normalizer update."""
        return ToyState(
            jnp.array([[1.0, 3.0], [4.0, 2.0]]),
            jnp.array([[1.0, 0.5, 2.0], [3.0, -1.0, 4.0]]),
            jnp.zeros(2, dtype=jnp.int32),
        )

    def step(self, state: ToyState, _action: jax.Array) -> tuple[ToyState, Any]:
        """Return an autoreset feature different from the terminal feature."""
        done = jnp.array([self.timeout, False]) & (state.steps == 0)
        next_state = ToyState(state.obs + 0.3, state.critic_obs - 0.1, state.steps + 1)
        return next_state, SimpleNamespace(
            reward=jnp.array([0.3, 1.5]) + state.steps * 0.1,
            done=done,
            terminated=jnp.zeros(2, dtype=bool),
            truncated=done,
            success=jnp.zeros(2, dtype=bool),
            collision=jnp.zeros(2, dtype=bool),
            episode_return=jnp.zeros(2),
            episode_length=state.steps + 1,
            terminal_critic_obs=next_state.critic_obs + 100,
        )


def config(**overrides: Any) -> dict[str, Any]:
    """Use tiny linear networks and multiple epochs to check shared shuffling."""
    return {
        "ppo_variant": "rsl_reference",
        "hidden_dims": [],
        "num_steps": 4,
        "num_minibatches": 2,
        "update_epochs": 2,
        "learning_rate": 5e-4,
        "gamma": 0.3,
        "gae_lambda": 0.95,
        **overrides,
    }


def test_reference_initializer_matches_torch_linear_bounds_and_nonzero_biases() -> None:
    """Fan-in bounds apply to every actor/critic layer and output bias."""
    cfg = config(hidden_dims=[32, 16])
    agent, _, _ = make_agent(12, 7, 9, cfg)
    assert set(agent.train.params) == {"actor", "critic", "std"}
    np.testing.assert_array_equal(agent.train.params["std"], np.ones(4))
    for name, fan_in in (("actor", 7), ("critic", 9)):
        for layer in agent.train.params[name]["params"].values():
            kernel, bias = np.asarray(layer["kernel"]), np.asarray(layer["bias"])
            assert np.max(np.abs(kernel)) <= 1 / np.sqrt(fan_in)
            assert np.max(np.abs(bias)) <= 1 / np.sqrt(fan_in)
            assert np.any(bias != 0)
            fan_in = kernel.shape[1]
    assert normalization_timing(cfg) == "online"
    with pytest.raises(ValueError, match="requires online"):
        normalization_timing({**cfg, "normalization_timing": "rollout"})
    assert invariant_training_config(cfg) != invariant_training_config(
        {**cfg, "ppo_variant": "rsl_aligned", "normalization_timing": "online"}
    )


def test_reference_timeout_uses_current_value_reward_and_done_mask() -> None:
    """Match pinned RSL's timeout approximation rather than terminal-next value."""
    cfg = config()
    env = ToyEnv(timeout=True)
    agent, actor, critic = make_agent(31, 2, 3, cfg)
    result = jax.jit(make_rollout(env, actor, critic, cfg))(agent, env.reset())
    transitions = result.transitions
    np.testing.assert_allclose(
        transitions.rewards[0, 0], 0.3 + cfg["gamma"] * transitions.values[0, 0], rtol=2e-6
    )
    assert float(transitions.next_values[0, 0]) == 0
    np.testing.assert_allclose(
        transitions.next_values[:-1, 1], transitions.values[1:, 1], rtol=2e-6
    )
    assert float(result.actor_norm.count) == 8


def test_rollout_counts_latched_success_only_on_done_and_reduces_weighted_rewards() -> None:
    """A one-step-early success flag must not double-count completed episodes."""

    class LatchRewardEnv(ToyEnv):
        def step(self, state: ToyState, action: jax.Array) -> tuple[ToyState, Any]:
            """Latch success before termination and emit known weighted contributions."""
            next_state, info = super().step(state, action)
            first = jnp.array([True, False])
            info.success = first & (state.steps <= 1)
            info.done = first & (state.steps == 1)
            info.terminated = info.done
            info.reward_components = jnp.tile(jnp.arange(11), (2, 1)) * (state.steps[:, None] + 1)
            return next_state, info

    cfg, env = config(), LatchRewardEnv()
    agent, actor, critic = make_agent(14, 2, 3, cfg)
    result = jax.jit(make_rollout(env, actor, critic, cfg))(agent, env.reset())
    assert float(result.episode_stats[:, 0].sum()) == 1
    assert float(result.episode_stats[:, 1].sum()) == 1
    np.testing.assert_array_equal(result.reward_components.mean(axis=0), np.arange(11) * 2.5)


def test_random_initial_episode_lengths_only_change_counters() -> None:
    """Initial offsets stay in range without adding interactions or changing inputs."""
    state = ToyEnv.reset()
    randomized = randomize_initial_episode_lengths(state, jax.random.PRNGKey(17), 1200)
    np.testing.assert_array_equal(randomized.obs, state.obs)
    np.testing.assert_array_equal(randomized.critic_obs, state.critic_obs)
    assert np.all(np.asarray(randomized.steps) >= 0)
    assert np.all(np.asarray(randomized.steps) < 1200)
    assert np.any(np.asarray(randomized.steps) != 0)


def test_direct_std_npz_and_torch_export_preserve_unclipped_scales(tmp_path: Path) -> None:
    """Both deployment formats retain direct scales outside historical logstd limits."""
    import torch

    cfg = config()
    agent, _, _ = make_agent(11, 2, 3, cfg)
    std = jnp.array([0.0001, 0.1, 1.0, 9.0])
    params = {**agent.train.params, "std": std}
    meta = {"hidden_dims": [], "obs_dim": 2, "ppo_semantics": ppo_semantics(cfg)}
    save_policy_pair(
        tmp_path,
        meta,
        params["actor"],
        Moments.create(2),
        exploration_logstd(params),
        std=std,
        critic_params=params["critic"],
        critic_moments=Moments.create(3),
    )
    with np.load(tmp_path / "policy.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["std"], std)
        np.testing.assert_allclose(data["logstd"], np.log(std))
    payload = torch.load(tmp_path / "policy.pt", map_location="cpu", weights_only=True)
    np.testing.assert_array_equal(payload["model_state_dict"]["std"], std)
    assert payload["crazyflow_metadata"]["ppo_semantics"]["noise_std_type"] == "scalar"
    assert float(std[0]) < math.exp(-5)
