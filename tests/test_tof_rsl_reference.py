"""Differential CPU checks against Torch PPO, without drone physics or GPU."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization, struct

from crazyflow.tof.policy import Moments, save_policy_pair
from crazyflow.tof.train import (
    exploration_logstd,
    invariant_training_config,
    make_agent,
    make_rollout,
    make_update,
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


def test_reference_ppo_matches_torch_direct_std_adam_and_shared_epoch_permutation() -> None:
    """Compare all updated parameters to an independent pinned-RSL-style oracle."""
    import torch

    torch.set_num_threads(1)
    cfg, env = config(), ToyEnv()
    agent, actor, critic = make_agent(79, 2, 3, cfg)
    rollout = make_rollout(env, actor, critic, cfg)(agent, env.reset())
    tr = jax.device_get(rollout.transitions)

    def tensor(value: Any, *, grad: bool = False) -> Any:
        return torch.tensor(np.array(value), dtype=torch.float32, requires_grad=grad)

    parameters = {
        name: {
            key: tensor(value, grad=True)
            for key, value in agent.train.params[name]["params"]["layer_0"].items()
        }
        for name in ("actor", "critic")
    }
    std = tensor(agent.train.params["std"], grad=True)
    all_parameters = [*parameters["actor"].values(), *parameters["critic"].values(), std]
    optimizer = torch.optim.Adam(all_parameters, lr=cfg["learning_rate"])
    # Independent reverse GAE recurrence; all toy transitions are nonterminal.
    advantage = np.zeros_like(tr.values)
    carry = np.zeros(env.num_envs, dtype=np.float32)
    for index in range(cfg["num_steps"] - 1, -1, -1):
        delta = tr.rewards[index] + cfg["gamma"] * tr.next_values[index] - tr.values[index]
        carry = delta + cfg["gamma"] * cfg["gae_lambda"] * carry
        advantage[index] = carry
    returns = tensor((advantage + tr.values).reshape(-1))
    adv = tensor(advantage.reshape(-1))
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    obs = tensor(tr.obs.reshape(-1, 2))
    critic_obs = tensor(tr.critic_obs.reshape(-1, 3))
    actions = tensor(tr.actions.reshape(-1, 4))
    old_logprob = tensor(tr.logprob.reshape(-1))
    old_value = tensor(tr.values.reshape(-1))
    old_mean = tensor(tr.means.reshape(-1, 4))
    old_std = std.detach().clone()
    _, shuffle_key = jax.random.split(rollout.rng)
    indices = np.array(jax.random.permutation(shuffle_key, 8), copy=True).reshape(2, 4)
    lr = cfg["learning_rate"]
    for _ in range(cfg["update_epochs"]):
        for ids in indices:
            mean = obs[ids] @ parameters["actor"]["kernel"] + parameters["actor"]["bias"]
            value = (
                critic_obs[ids] @ parameters["critic"]["kernel"] + parameters["critic"]["bias"]
            ).squeeze(-1)
            dist = torch.distributions.Normal(mean, std.expand_as(mean))
            logprob = dist.log_prob(actions[ids]).sum(-1)
            with torch.no_grad():
                kl = (
                    (
                        torch.log(std / old_std + 1e-5)
                        + (old_std.square() + (old_mean[ids] - mean).square()) / (2 * std.square())
                        - 0.5
                    )
                    .sum(-1)
                    .mean()
                    .item()
                )
                if kl > 0.02:
                    lr = max(1e-5, lr / 1.5)
                elif 0 < kl < 0.005:
                    lr = min(1e-2, lr * 1.5)
                optimizer.param_groups[0]["lr"] = lr
            ratio = (logprob - old_logprob[ids]).exp()
            policy_loss = torch.maximum(-adv[ids] * ratio, -adv[ids] * ratio.clamp(0.8, 1.2)).mean()
            clipped_value = old_value[ids] + (value - old_value[ids]).clamp(-0.2, 0.2)
            value_loss = torch.maximum(
                (value - returns[ids]).square(), (clipped_value - returns[ids]).square()
            ).mean()
            loss = policy_loss + value_loss - 0.005 * dist.entropy().sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_parameters, 1.0)
            optimizer.step()
    actual, _, metrics = make_update(env, actor, critic, cfg)(agent, env.reset())
    for name in ("actor", "critic"):
        for key, expected in parameters[name].items():
            np.testing.assert_allclose(
                actual.train.params[name]["params"]["layer_0"][key],
                expected.detach().numpy(),
                rtol=4e-5,
                atol=8e-7,
            )
    np.testing.assert_allclose(actual.train.params["std"], std.detach().numpy(), atol=8e-7)
    np.testing.assert_allclose(metrics["lr"], lr, rtol=2e-6)
    assert int(actual.train.step) == 4


def test_random_initial_episode_lengths_only_change_counters() -> None:
    """Initial offsets stay in range without adding interactions or changing inputs."""
    state = ToyEnv.reset()
    randomized = randomize_initial_episode_lengths(state, jax.random.PRNGKey(17), 1200)
    np.testing.assert_array_equal(randomized.obs, state.obs)
    np.testing.assert_array_equal(randomized.critic_obs, state.critic_obs)
    assert np.all(np.asarray(randomized.steps) >= 0)
    assert np.all(np.asarray(randomized.steps) < 1200)
    assert np.any(np.asarray(randomized.steps) != 0)


def test_reference_msgpack_resume_reproduces_next_update(tmp_path: Path) -> None:
    """Direct std and online moments survive a complete toy-state restore."""
    cfg, env = config(), ToyEnv(timeout=True)
    agent, actor, critic = make_agent(41, 2, 3, cfg)
    update = make_update(env, actor, critic, cfg)
    agent, state, _ = update(agent, env.reset())
    path = tmp_path / "toy.msgpack"
    path.write_bytes(serialization.to_bytes((agent, state)))
    template, restored_actor, restored_critic = make_agent(41, 2, 3, cfg)
    restored = serialization.from_bytes((template, env.reset()), path.read_bytes())
    expected = update(agent, state)
    actual = make_update(env, restored_actor, restored_critic, cfg)(*restored)
    for actual_leaf, expected_leaf in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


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
