"""CPU checks for constrained raw Gaussian exploration and the APPO learner."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct

from crazyflow.tof.appo import APPOBatch, make_learner
from crazyflow.tof.policy import gaussian_logprob
from crazyflow.tof.runtime import rollout_metrics
from crazyflow.tof.train import (
    action_std_bounds,
    exploration_logstd,
    invariant_training_config,
    make_agent,
    make_rollout,
    ppo_semantics,
    project_action_std,
)


@struct.dataclass
class State:
    """A deterministic stream of inputs for a tiny asymmetric actor/critic."""

    obs: jax.Array
    critic_obs: jax.Array
    steps: jax.Array


class Env:
    """Two nonterminating worlds; no physics or device-to-host transfers."""

    num_envs = 2

    @staticmethod
    def reset() -> State:
        """Initialize distinct input features and zero episode counters."""
        return State(jnp.array([[1.0, 3.0], [4.0, 2.0]]), jnp.ones((2, 3)), jnp.zeros(2))

    @staticmethod
    def step(state: State, _action: jax.Array) -> tuple[State, Any]:
        """Return increasing features with known rewards and no resets."""
        next_state = state.replace(
            obs=state.obs + 0.1, critic_obs=state.critic_obs + 0.2, steps=state.steps + 1
        )
        return next_state, SimpleNamespace(
            reward=jnp.array([0.5, 1.5]),
            done=jnp.zeros(2, bool),
            terminated=jnp.zeros(2, bool),
            truncated=jnp.zeros(2, bool),
            success=jnp.zeros(2, bool),
            collision=jnp.zeros(2, bool),
            episode_return=jnp.zeros(2),
            episode_length=next_state.steps,
            terminal_critic_obs=next_state.critic_obs,
        )


def config(**overrides: Any) -> dict[str, Any]:
    """Use one optimizer step so projected and unconstrained Adam states can be compared."""
    return {
        "ppo_variant": "rsl_reference",
        "hidden_dims": [],
        "num_steps": 4,
        "num_minibatches": 1,
        "update_epochs": 1,
        "learning_rate": 5e-4,
        **overrides,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"action_std_min": 0.1},
        {"action_std_max": 1.0},
        {"action_std_min": 0.0, "action_std_max": 1.0},
        {"action_std_min": -0.1, "action_std_max": 1.0},
        {"action_std_min": 2.0, "action_std_max": 1.0},
        {"action_std_min": 0.1, "action_std_max": float("inf")},
        {"action_std_min": float("nan"), "action_std_max": 1.0},
        {"action_std_min": False, "action_std_max": 1.0},
        {"action_std_min": "0.1", "action_std_max": 1.0},
        {"action_std_min": 0.1, "action_std_max": 0.5, "init_noise_std": 1.0},
        {"action_std_min": 0.1, "action_std_max": 1.0, "ppo_variant": "legacy"},
    ],
)
def test_invalid_constraints_fail_before_training(overrides: dict[str, Any]) -> None:
    """Reject incomplete, nonpositive, nonfinite and incompatible configurations."""
    with pytest.raises(ValueError, match="action_std"):
        make_agent(7, 2, 3, config(**overrides))


def test_unset_constraints_preserve_old_parameters_and_resume_configuration() -> None:
    """The historical learner has no implicit projection or added resume invariant."""
    cfg = config()
    params = {"std": jnp.array([-0.1, 0.1, 2.0, 30.0]), "actor": jnp.array([7.0])}
    assert project_action_std(params, action_std_bounds(cfg)) is params
    assert invariant_training_config(cfg) == invariant_training_config(
        cfg | {"action_std_min": None, "action_std_max": None}
    )
    bounded = cfg | {"action_std_min": 0.05, "action_std_max": 1.0}
    assert invariant_training_config(cfg) != invariant_training_config(bounded)
    assert ppo_semantics(cfg)["action_std_constraint"] == "none"
    assert ppo_semantics(bounded)["action_std_constraint"] == "post_adam_parameter_projection"


def test_extreme_optimizer_updates_project_only_std_to_positive_interval() -> None:
    """Finite arbitrarily large steps cannot make constrained exploration negative."""
    params = {"std": jnp.full((4,), 0.5), "actor": jnp.array([7.0])}
    update = {"std": jnp.array([-1e30, -1.0, 1.0, 1e30]), "actor": jnp.array([2.0])}
    projected = jax.jit(lambda p, u: project_action_std(optax.apply_updates(p, u), (0.05, 1.0)))(
        params, update
    )
    np.testing.assert_allclose(projected["std"], [0.05, 0.05, 1.0, 1.0])
    np.testing.assert_array_equal(projected["actor"], [9.0])
    assert np.all(np.isfinite(np.asarray(exploration_logstd(projected))))


def test_projection_follows_adam_without_resetting_its_moments() -> None:
    """One APPO step differs solely by clipped std; all Adam moments are retained."""
    cfg = config(entropy_coef=1000.0, learning_rate=0.5, desired_kl=0.0)
    bounded = cfg | {"action_std_min": 0.05, "action_std_max": 1.005}
    env = Env()
    free, actor, critic = make_agent(11, 2, 3, cfg)
    constrained, _, _ = make_agent(11, 2, 3, bounded)
    collected = jax.jit(make_rollout(env, actor, critic, cfg))(free, env.reset())
    batch = APPOBatch(
        collected.transitions,
        exploration_logstd(free.train.params),
        jnp.array(0),
        free.actor_norm,
        free.critic_norm,
        collected.actor_norm,
        collected.critic_norm,
    )
    free, free_metrics = make_learner(actor, critic, cfg)(free, batch, jnp.array(0))
    constrained, metrics = make_learner(actor, critic, bounded)(constrained, batch, jnp.array(0))
    assert bool(free_metrics["appo_accepted"])
    assert bool(metrics["appo_accepted"])
    assert np.any(np.asarray(free.train.params["std"]) > 1.005)
    np.testing.assert_allclose(
        constrained.train.params["std"], jnp.clip(free.train.params["std"], 0.05, 1.005)
    )
    for name in ("actor", "critic"):
        for actual, expected in zip(
            jax.tree.leaves(constrained.train.params[name]),
            jax.tree.leaves(free.train.params[name]),
        ):
            np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(
        jax.tree.leaves(constrained.train.opt_state), jax.tree.leaves(free.train.opt_state)
    ):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(metrics["action_std_channels"], constrained.train.params["std"])


def test_rollout_sampling_and_logprob_use_the_same_constrained_std() -> None:
    """Recover every sampled raw action from its RNG and independently score its density."""
    cfg = config(action_std_min=0.05, action_std_max=1.0)
    agent, actor, critic = make_agent(19, 2, 3, cfg)
    std = jnp.array([0.05, 0.2, 0.7, 1.0])
    agent = agent.replace(train=agent.train.replace(params={**agent.train.params, "std": std}))
    result = jax.jit(make_rollout(Env(), actor, critic, cfg))(agent, Env.reset())
    key = agent.rng
    for index in range(cfg["num_steps"]):
        key, noise_key = jax.random.split(key)
        tr = result.transitions
        expected = tr.means[index] + std * jax.random.normal(noise_key, tr.actions[index].shape)
        np.testing.assert_allclose(tr.actions[index], expected, atol=2e-7)
        residual = (np.asarray(tr.actions[index]) - np.asarray(tr.means[index])) / np.asarray(std)
        expected_logprob = -0.5 * np.sum(
            residual**2 + 2 * np.log(np.asarray(std)) + np.log(2 * np.pi), axis=-1
        )
        np.testing.assert_allclose(tr.logprob[index], expected_logprob, atol=1e-6)
        np.testing.assert_allclose(
            tr.logprob[index],
            gaussian_logprob(tr.means[index], jnp.log(std), tr.actions[index]),
            atol=1e-6,
        )


def test_yaw_saturation_reports_collected_actions_before_parameter_update() -> None:
    """The diagnostic is the exact raw-action rollout fraction, not the final policy mean."""
    cfg = config(action_std_min=0.05, action_std_max=1.0)
    env = Env()
    agent, actor, critic = make_agent(23, 2, 3, cfg)
    collected = make_rollout(env, actor, critic, cfg)(agent, env.reset())
    sampled = collected.transitions.actions
    expected = jnp.mean(jnp.abs(jnp.tanh(sampled[..., 2])) >= 0.99)
    metrics = rollout_metrics(collected)
    np.testing.assert_array_equal(metrics["yaw_saturation"], expected)
    mean_commands = jnp.tanh(collected.transitions.means[..., 2])
    np.testing.assert_allclose(
        metrics["yaw_sample_abs"], jnp.mean(jnp.abs(jnp.tanh(sampled[..., 2])))
    )
    np.testing.assert_allclose(metrics["yaw_mean_abs"], jnp.mean(jnp.abs(mean_commands)))
    np.testing.assert_array_equal(
        metrics["yaw_mean_saturation"], jnp.mean(jnp.abs(mean_commands) >= 0.99)
    )
    np.testing.assert_allclose(
        metrics["yaw_raw_mean_abs"], jnp.mean(jnp.abs(collected.transitions.means[..., 2]))
    )
    assert float(metrics["yaw_rate_valid_fraction"]) == 0
    assert float(metrics["smooth_diagnostics_available"]) == 0
