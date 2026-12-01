"""On-policy JAX/Flax/Optax PPO with batched Crazyflow physics on the same device.

Follows the functional JIT/scan design in the official crazyflow_experiments PPO
used by research. The current task uses native dynamics, static mixed-density
maps and five navigation rewards; CrazyRL observation/action interfaces remain.
Gradients are calculated only for the PPO network loss, never physics.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable

    from crazyflow.tof.config import EnvConfig
    from crazyflow.tof.env import EnvState, ToFEnv

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization, struct
from flax.training.train_state import TrainState

from crazyflow.tof.config import env_config, load_config
from crazyflow.tof.logging import (
    METRIC_SEMANTICS,
    NAVIGATION_METRIC_SEMANTICS,
    NAVIGATION_STEP_UNIT,
    TrainingLogger,
)
from crazyflow.tof.policy import MLP, Moments, PolicyExportError, gaussian_logprob, save_policy_pair
from crazyflow.tof.rewards import navigation_smooth_terms, navigation_speed_terms, reward_names
from crazyflow.tof.scene import density_levels


@struct.dataclass
class Agent:
    train: TrainState
    actor_norm: Moments
    critic_norm: Moments
    rng: jax.Array
    lr: jax.Array


class Transition(NamedTuple):
    obs: jax.Array
    critic_obs: jax.Array
    actions: jax.Array
    logprob: jax.Array
    values: jax.Array
    rewards: jax.Array
    done: jax.Array
    next_values: jax.Array
    means: jax.Array


class Rollout(NamedTuple):
    """Collected features and the normalizers used for the next policy step."""

    state: EnvState
    rng: jax.Array
    actor_norm: Moments
    critic_norm: Moments
    transitions: Transition
    episode_stats: jax.Array
    reward_components: jax.Array
    level_stats: jax.Array
    diagnostics: jax.Array


NAVIGATION_SCENE_DIAGNOSTIC_NAMES = (
    "speed_actual_m_s",
    "speed_target_m_s",
    "speed_overspeed_fraction",
    "speed_relative_error",
    "clearance_near_fraction",
    "clearance_nearest_surface_m",
    "progress_capped_fraction",
)

ROLLOUT_DIAGNOSTIC_NAMES = (
    (
        "smooth_slew_l2",
        "smooth_magnitude",
        "smooth_delta_cost",
        "smooth_magnitude_cost",
        "smooth_identity_error",
        "reward_identity_error",
        "yaw_rate_abs_rad_s",
        "smooth_diagnostics_available",
        "yaw_rate_valid_fraction",
    )
    + NAVIGATION_SCENE_DIAGNOSTIC_NAMES
    + ("navigation_diagnostics_valid_fraction",)
)


def ppo_variant(cfg: dict[str, Any]) -> str:
    """Select explicit semantics; old checkpoint configurations remain legacy."""
    variant = cfg.get("ppo_variant", "legacy")
    if variant not in ("legacy", "rsl_aligned", "rsl_reference"):
        raise ValueError("ppo_variant must be legacy, rsl_aligned or rsl_reference")
    return variant


def normalization_timing(cfg: dict[str, Any]) -> str:
    """Keep historical timing; the reference profile requires online moments."""
    timing = cfg.get(
        "normalization_timing", "online" if ppo_variant(cfg) == "rsl_reference" else "rollout"
    )
    if timing not in ("rollout", "online"):
        raise ValueError("normalization_timing must be rollout or online")
    if ppo_variant(cfg) == "rsl_reference" and timing != "online":
        raise ValueError("rsl_reference requires online observation normalization")
    return timing


def exploration_logstd(params: dict[str, Any]) -> jax.Array:
    """Use direct positive RSL std, or preserve historical clipped logstd."""
    if "std" in params:
        return jnp.log(params["std"])
    return jnp.clip(params["logstd"], -5, 2)


def action_std_bounds(cfg: dict[str, Any]) -> tuple[float, float] | None:
    """Validate optional direct Gaussian std constraints outside the JAX loop."""
    lower, upper = cfg.get("action_std_min"), cfg.get("action_std_max")
    if lower is None and upper is None:
        return None
    if lower is None or upper is None:
        raise ValueError("action_std_min and action_std_max must be specified together")
    if ppo_variant(cfg) != "rsl_reference":
        raise ValueError("action_std bounds require rsl_reference direct std parameters")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float)) for value in (lower, upper)
    ):
        raise ValueError("action_std bounds must be positive finite numbers")
    lower, upper = float(lower), float(upper)
    if not np.isfinite(lower) or not np.isfinite(upper) or not 0 < lower <= upper:
        raise ValueError("action_std bounds require 0 < action_std_min <= action_std_max")
    return lower, upper


def project_action_std(
    params: dict[str, Any], bounds: tuple[float, float] | None
) -> dict[str, Any]:
    """Project direct std after Adam; retain optimizer moments and every other parameter."""
    if bounds is None:
        return params
    return {**params, "std": jnp.clip(params["std"], *bounds)}


def ppo_semantics(cfg: dict[str, Any]) -> dict[str, Any]:
    """Persist the exact learner choices next to every native/Torch export."""
    reference = ppo_variant(cfg) == "rsl_reference"
    return {
        "profile": ppo_variant(cfg),
        "noise_std_type": "scalar" if reference else "log",
        "initialization": "torch_linear" if reference else "orthogonal",
        "normalization_timing": normalization_timing(cfg),
        "shuffle_each_epoch": not reference,
        "timeout_bootstrap": "current_value_reward" if reference else "terminal_next_value",
        "init_at_random_episode_length": bool(cfg.get("init_at_random_episode_length", False)),
        "action_std_bounds": action_std_bounds(cfg),
        "action_std_constraint": (
            "post_adam_parameter_projection" if action_std_bounds(cfg) is not None else "none"
        ),
    }


def randomize_initial_episode_lengths(state: Any, key: jax.Array, maximum: int) -> Any:
    """Match RSL's initial episode counter offsets without advancing physics."""
    return state.replace(
        steps=jax.random.randint(key, state.steps.shape, 0, maximum, dtype=state.steps.dtype)
    )


def rsl_gradient_clip(max_norm: float) -> optax.GradientTransformation:
    """Match Torch clip_grad_norm_'s epsilon and common global scaling factor."""

    def initialize(_params: Any) -> optax.EmptyState:
        return optax.EmptyState()

    def update(gradients: Any, state: Any, params: Any = None) -> tuple[Any, Any]:
        del params
        factor = jnp.minimum(1.0, max_norm / (optax.tree.norm(gradients) + 1e-6))
        return jax.tree.map(lambda gradient: gradient * factor, gradients), state

    return optax.GradientTransformation(initialize, update)


def invariant_training_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize backwards-compatible defaults before checking a full resume."""
    values = {
        key: value
        for key, value in cfg.items()
        if key
        not in (
            "iterations",
            "save_interval",
            "save_seconds",
            "log_interval",
            "tensorboard",
            "tensorboard_interval",
            "tensorboard_seconds",
            "tensorboard_flush_seconds",
            "keep_policy_history",
        )
    }
    variant = ppo_variant(values)
    values.setdefault("ppo_variant", variant)
    values.setdefault("normalization_until", 100_000_000 if variant != "legacy" else None)
    values.setdefault("normalization_timing", normalization_timing(values))
    bounds = action_std_bounds(values)
    if bounds is None:
        values.pop("action_std_min", None)
        values.pop("action_std_max", None)
    else:
        values["action_std_min"], values["action_std_max"] = bounds
    if variant == "rsl_reference" or "init_at_random_episode_length" in values:
        values.setdefault("init_at_random_episode_length", False)
    schedule = curriculum_schedule(values)
    if schedule:
        values["curriculum_schedule"] = schedule
    else:
        values.pop("curriculum_schedule", None)
    return values


def curriculum_schedule(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate explicit task stages, without permitting changes to the plant."""
    schedule = cfg.get("curriculum_schedule")
    if schedule is None:
        return []
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("curriculum_schedule must be a nonempty list or null")
    allowed = {
        "obstacle_min_distance",
        "hover_hold_seconds",
        "reward_speed_excess",
        "reward_speed_match",
    }
    stages, previous = [], -1
    for stage in schedule:
        if not isinstance(stage, dict) or set(stage) != {"start_iteration", "environment"}:
            raise ValueError("Each curriculum stage requires start_iteration and environment")
        start = stage["start_iteration"]
        if isinstance(start, bool) or not isinstance(start, int) or start <= previous:
            raise ValueError(
                "Curriculum start_iteration values must be strictly increasing integers"
            )
        if previous == -1 and start != 0:
            raise ValueError("curriculum_schedule must start at iteration 0")
        overrides = stage["environment"]
        if not isinstance(overrides, dict) or not overrides or set(overrides) - allowed:
            raise ValueError(f"Curriculum environment overrides are limited to {sorted(allowed)}")
        clean = {}
        for name, value in overrides.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Curriculum {name} must be a finite nonnegative number")
            value = float(value)
            if (
                not np.isfinite(value)
                or value < 0
                or (name == "obstacle_min_distance" and value == 0)
            ):
                raise ValueError(f"Invalid curriculum {name}: {value}")
            clean[name] = value
        stages.append({"start_iteration": start, "environment": clean})
        previous = start
    return stages


def curriculum_stage(schedule: list[dict[str, Any]], iteration: int) -> int | None:
    """Select the stage before the zero-based update at ``iteration`` begins."""
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if not schedule:
        return None
    return max(
        index for index, stage in enumerate(schedule) if stage["start_iteration"] <= iteration
    )


def curriculum_environment(
    initial: EnvConfig, schedule: list[dict[str, Any]], iteration: int
) -> EnvConfig:
    """Apply cumulative task overrides while retaining every physical setting."""
    index = curriculum_stage(schedule, iteration)
    overrides = {}
    for stage in schedule[: index + 1] if index is not None else []:
        overrides.update(stage["environment"])
    return dataclasses.replace(initial, **overrides)


def resume_environment_config(initial: EnvConfig, payload: dict[str, Any]) -> EnvConfig:
    """Recover the saved constructor, distinct from its adaptive runtime config.

    Historical checkpoints lack env_initial_config and were constructed from
    the original YAML. Both paths embed the saved physical table so a changed
    external TOML cannot alter a resumed plant.
    """
    constructor = env_config(payload.get("env_initial_config", initial.to_dict()))
    return dataclasses.replace(
        constructor,
        model_params_path=None,
        model_params=payload["env_runtime"]["config"]["model_params"],
    )


def curriculum_reset_record(
    schedule: list[dict[str, Any]],
    index: int,
    iteration: int,
    num_envs: int,
    reset_key: list[int],
    runtime: dict[str, Any],
) -> dict[str, Any]:
    """Describe a full stage reset without serializing an environment instance."""
    return {
        "event": "stage_reset",
        "stage": index,
        "start_iteration": schedule[index]["start_iteration"],
        "completed_iterations": iteration,
        "next_update": iteration + 1,
        "reset_envs": num_envs,
        "reset_key": reset_key,
        "map_seed": runtime["config"]["map_seed"],
        "map_generation": runtime["generation"],
        "active_map": runtime["active_map"],
        "environment_overrides": schedule[index]["environment"],
    }


def start_curriculum_stage(
    initial: EnvConfig,
    schedule: list[dict[str, Any]],
    iteration: int,
    agent: Agent,
    num_envs: int,
    device: str,
    env_factory: Callable[..., Any],
    physical_params: dict[str, Any],
) -> tuple[Any, Agent, Any, int, dict[str, Any]]:
    """Rebuild task maps and reset all worlds, preserving optimizer and moments.

    The injected factory also permits pure toy checks without a simulator or a
    PPO update. Only the policy RNG advances when a stage resets its worlds.
    """
    index = curriculum_stage(schedule, iteration)
    if index is None:
        raise ValueError("A stage reset requires a curriculum_schedule")
    config = dataclasses.replace(
        curriculum_environment(initial, schedule, iteration),
        model_params_path=None,
        model_params=physical_params,
    )
    env = env_factory(config, num_envs=num_envs, device=device)
    key, reset_key = jax.random.split(agent.rng)
    agent = agent.replace(rng=key)
    state = env.reset(reset_key)
    record = curriculum_reset_record(
        schedule, index, iteration, num_envs, np.asarray(reset_key).tolist(), env.runtime_state()
    )
    return env, agent, state, index, record


def gaussian_kl(
    old_mean: jax.Array, old_logstd: jax.Array, mean: jax.Array, logstd: jax.Array
) -> jax.Array:
    """Old-to-new diagonal Gaussian KL, including the pinned RSL log epsilon."""
    old_std, std = jnp.exp(old_logstd), jnp.exp(logstd)
    return jnp.mean(
        jnp.sum(
            jnp.log(std / old_std + 1e-5)
            + (old_std**2 + (old_mean - mean) ** 2) / (2 * std**2)
            - 0.5,
            axis=-1,
        )
    )


def normalize_advantages(advantage: jax.Array) -> jax.Array:
    """Standardize the complete rollout with RSL's sample standard deviation."""
    return (advantage - advantage.mean()) / (advantage.std(ddof=1) + 1e-8)


def adaptive_learning_rate(lr: jax.Array, kl: jax.Array, desired_kl: float) -> jax.Array:
    """Apply pinned RSL's KL thresholds and learning-rate bounds."""
    return jnp.where(
        kl > desired_kl * 2,
        jnp.maximum(1e-5, lr / 1.5),
        jnp.where((kl < desired_kl / 2) & (kl > 0), jnp.minimum(1e-2, lr * 1.5), lr),
    )


def update_normalizer(moments: Moments, observations: jax.Array, until: int | None) -> Moments:
    """Freeze empirical statistics after the configured sample-count threshold."""
    if until is None:
        return moments.update(observations)
    return jax.lax.cond(
        moments.count < until,
        lambda _: moments.update(observations),
        lambda _: moments,
        operand=None,
    )


def advantages(
    rewards: jax.Array,
    values: jax.Array,
    next_values: jax.Array,
    done: jax.Array,
    gamma: float,
    lam: float,
) -> tuple[jax.Array, jax.Array]:
    """GAE with transition-specific bootstrap values and barriers at every reset."""

    def one(gae: jax.Array, transition: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        reward, value, next_value, terminal = transition
        delta = reward + gamma * next_value - value
        gae = delta + gamma * lam * (1.0 - terminal) * gae
        return gae, gae

    _, adv = jax.lax.scan(
        one, jnp.zeros_like(rewards[0]), (rewards, values, next_values, done), reverse=True
    )
    return adv, adv + values


def make_agent(
    seed: int, actor_dim: int, critic_dim: int, cfg: dict[str, Any]
) -> tuple[Agent, MLP, MLP]:
    """Initialize the actor, asymmetric critic, optimizer and observation moments."""
    hidden = tuple(cfg.get("hidden_dims", [256, 256, 128, 64]))
    reference = ppo_variant(cfg) == "rsl_reference"
    std_bounds = action_std_bounds(cfg)
    initialization = "torch_linear" if reference else "orthogonal"
    actor = MLP(hidden, initialization=initialization)
    critic = MLP(hidden, output_dim=1, output_scale=1.0, initialization=initialization)
    key, k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 3)
    params = {
        "actor": actor.init(k1, jnp.zeros((1, actor_dim))),
        "critic": critic.init(k2, jnp.zeros((1, critic_dim))),
    }
    if reference:
        initial_std = float(cfg.get("init_noise_std", 1.0))
        if not np.isfinite(initial_std) or initial_std <= 0:
            raise ValueError("init_noise_std must be positive and finite")
        if std_bounds is not None and not std_bounds[0] <= initial_std <= std_bounds[1]:
            raise ValueError("init_noise_std must lie within action_std_min/action_std_max")
        params["std"] = jnp.full((4,), initial_std, dtype=jnp.float32)
    else:
        params["logstd"] = jnp.full((4,), float(cfg.get("init_logstd", 0.0)), dtype=jnp.float32)
    # Scaling by the adaptive learning rate happens after Adam, as in RSL's PPO.
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    tx = optax.chain(
        rsl_gradient_clip(max_grad_norm) if reference else optax.clip_by_global_norm(max_grad_norm),
        optax.scale_by_adam(eps=1e-8 if ppo_variant(cfg) != "legacy" else 1e-5),
        optax.scale(-1.0),
    )
    train = TrainState.create(apply_fn=actor.apply, params=params, tx=tx)
    train = train.replace(step=jnp.array(0, jnp.int32))
    return (
        Agent(
            train,
            Moments.create(actor_dim),
            Moments.create(critic_dim),
            key,
            jnp.array(cfg.get("learning_rate", 5e-4)),
        ),
        actor,
        critic,
    )


def make_rollout(
    env: ToFEnv, actor: MLP, critic: MLP, cfg: dict[str, Any]
) -> Callable[[Agent, EnvState], Rollout]:
    """Collect raw rollout features or the exact online-normalized policy inputs.

    Online statistics count only observations returned by ``env.step``. The
    initial reset observation is raw, as in RSL's first action before its first
    normalizer call. Historical profiles use terminal-next timeout values; the
    reference profile reproduces RSL's current-value reward compensation.
    Terminal observations do not add a second sample to the statistics.
    """
    aligned = ppo_variant(cfg) != "legacy"
    reference = ppo_variant(cfg) == "rsl_reference"
    online = normalization_timing(cfg) == "online"
    normalization_until = cfg.get("normalization_until", 100_000_000 if aligned else None)
    if normalization_until is not None and (
        not isinstance(normalization_until, int) or normalization_until <= 0
    ):
        raise ValueError("normalization_until must be a positive integer or null")
    horizon = int(cfg.get("num_steps", 120))
    task = getattr(env, "cfg", None)
    pool = getattr(task, "map_mode", "legacy") == "fixed_pool"
    levels = len(task.map_pool_distances) if pool else 0
    component_count = len(reward_names(getattr(task, "reward_profile", "legacy")))

    def feature(moments: Moments, observations: jax.Array) -> jax.Array:
        normalized = moments.normalize(observations)
        return jnp.where(moments.count > 0, normalized, observations) if online else normalized

    def rollout(agent: Agent, state: EnvState) -> Rollout:
        params = agent.train.params

        def collect(
            carry: tuple[EnvState, jax.Array, Moments, Moments], _
        ) -> tuple[
            tuple[EnvState, jax.Array, Moments, Moments],
            tuple[Transition, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            state, key, actor_norm, critic_norm = carry
            key, noise_key = jax.random.split(key)
            obs, critic_obs = feature(actor_norm, state.obs), feature(critic_norm, state.critic_obs)
            mean = actor.apply(params["actor"], obs)
            logstd = exploration_logstd(params)
            action = mean + jnp.exp(logstd) * jax.random.normal(noise_key, mean.shape)
            logprob = gaussian_logprob(mean, logstd, action)
            value = critic.apply(params["critic"], critic_obs)[..., 0]
            next_state, info = env.step(state, jax.lax.stop_gradient(action))
            if online:
                actor_norm = update_normalizer(actor_norm, next_state.obs, normalization_until)
                critic_norm = update_normalizer(
                    critic_norm, next_state.critic_obs, normalization_until
                )
            # terminal_critic_obs is the pre-reset next state for every world.
            # For nonterminals it equals the next policy observation, normalized
            # with the same freshly updated moments as that next policy step.
            next_obs = next_state.critic_obs if reference else info.terminal_critic_obs
            next_value = critic.apply(params["critic"], feature(critic_norm, next_obs))[..., 0]
            next_value = jnp.where(info.done if reference else info.terminated, 0, next_value)
            reward = info.reward
            if reference:
                # Pinned RSL process_env_step augments timeout reward with the
                # *current* transition value, then done cuts the GAE recursion.
                timeout = getattr(info, "truncated", info.done & ~info.terminated)
                reward = reward + float(cfg.get("gamma", 0.99)) * value * timeout
            transition = Transition(
                obs if online else state.obs,
                critic_obs if online else state.critic_obs,
                action,
                logprob,
                value,
                reward,
                info.done,
                next_value,
                mean,
            )
            statistics = jnp.array(
                [
                    jnp.sum(info.done),
                    jnp.sum(info.done & info.success),
                    jnp.sum(info.done & info.collision),
                    jnp.sum(jnp.where(info.done, info.episode_return, 0)),
                    jnp.sum(jnp.where(info.done, info.episode_length, 0)),
                    jnp.sum(info.done & getattr(info, "instability", jnp.zeros_like(info.done))),
                    jnp.sum(info.done & info.terminated & ~info.success),
                    jnp.sum(info.done & ~info.terminated & ~info.success),
                ]
            )
            components = getattr(
                info, "reward_components", jnp.zeros((env.num_envs, component_count))
            )
            # Only fixed-size reductions leave this scan. Environment reward is
            # checked before RSL's timeout value compensation, which is not a
            # physical reward term. Toy envs may omit task/action/rate fields.
            diagnostics = jnp.zeros((len(ROLLOUT_DIAGNOSTIC_NAMES),), jnp.float32)
            if hasattr(info, "reward_components"):
                diagnostics = diagnostics.at[5].set(
                    jnp.max(jnp.abs(info.reward - jnp.sum(components, axis=-1)))
                )
            if (
                getattr(task, "reward_profile", "legacy") == "navigation"
                and hasattr(state, "last_action")
                and hasattr(task, "reward_smooth")
                and hasattr(task, "reward_action")
            ):
                command = jnp.tanh(action)
                command = command.at[:, 3].set((command[:, 3] + 1) * 0.5)
                slew, magnitude, delta_cost, magnitude_cost = navigation_smooth_terms(
                    task, command, state.last_action
                )
                diagnostics = diagnostics.at[:4].set(
                    jnp.array(
                        [slew.mean(), magnitude.mean(), delta_cost.mean(), magnitude_cost.mean()]
                    )
                )
                endpoint_finite = jnp.ones((env.num_envs,), bool)
                for name in ("terminal_pos", "terminal_quat", "terminal_vel", "terminal_gyro"):
                    endpoint = getattr(info, name, None)
                    if endpoint is not None:
                        endpoint_finite &= jnp.all(jnp.isfinite(endpoint), axis=-1)
                # Nonfinite physics deliberately replaces all dense terms with
                # a terminal failure. Check the formula on valid endpoints only.
                smooth_error = jnp.abs(components[:, 3] - delta_cost - magnitude_cost)
                diagnostics = diagnostics.at[4].set(
                    jnp.max(jnp.where(endpoint_finite, smooth_error, 0))
                )
                diagnostics = diagnostics.at[7].set(1)
            terminal_gyro = getattr(info, "terminal_gyro", None)
            if terminal_gyro is not None:
                # Physical instability is an environment outcome, not a logging
                # exception. Exclude invalid endpoints and retain their count.
                valid_rate = jnp.isfinite(terminal_gyro[:, 2])
                diagnostics = diagnostics.at[6].set(
                    jnp.mean(jnp.where(valid_rate, jnp.abs(terminal_gyro[:, 2]), 0))
                )
                diagnostics = diagnostics.at[8].set(jnp.mean(valid_rate))
            terminal_velocity = getattr(info, "terminal_vel", None)
            terminal_position = getattr(info, "terminal_pos", None)
            obstacle_distance = getattr(info, "terminal_obstacle_distance", None)
            if (
                getattr(task, "reward_profile", "legacy") == "navigation"
                and terminal_velocity is not None
                and terminal_position is not None
                and obstacle_distance is not None
                and hasattr(state, "goal")
                and hasattr(state, "desired_speed_init")
                and hasattr(state, "sim")
                and hasattr(task, "reward_tracking")
                and hasattr(task, "reward_clearance_distance")
                and hasattr(task, "dt")
            ):
                # Reuse the physical step's nearest-surface query. The speed
                # tolerance is a diagnostic margin, not a reward deadband.
                speed = jnp.linalg.norm(terminal_velocity, axis=-1)
                distance = jnp.linalg.norm(state.goal - terminal_position, axis=-1)
                previous_distance = jnp.linalg.norm(
                    state.goal - state.sim.states.pos[:, 0], axis=-1
                )
                desired_speed, relative_error, _ = navigation_speed_terms(
                    task, distance, speed, state.desired_speed_init
                )
                progress = previous_distance - distance
                valid = (
                    jnp.isfinite(speed)
                    & jnp.isfinite(desired_speed)
                    & jnp.isfinite(relative_error)
                    & jnp.isfinite(obstacle_distance)
                    & jnp.isfinite(progress)
                    & (state.desired_speed_init > 0)
                )
                values = jnp.stack(
                    [
                        speed,
                        desired_speed,
                        (speed > desired_speed + 0.1).astype(jnp.float32),
                        relative_error,
                        (obstacle_distance < task.reward_clearance_distance).astype(jnp.float32),
                        obstacle_distance,
                        (progress > desired_speed * task.dt).astype(jnp.float32),
                    ],
                    axis=-1,
                )
                diagnostics = diagnostics.at[9:16].set(
                    jnp.mean(jnp.where(valid[:, None], values, 0), axis=0)
                )
                diagnostics = diagnostics.at[16].set(jnp.mean(valid))
            if pool:
                # Attribute terminal episodes to their pre-reset map; compact
                # reductions stay inside the same device scan as the rollout.
                membership = jax.nn.one_hot(state.map_id // task.maps_per_level, levels)
                sample_membership = membership
                if getattr(task, "map_layout", "uniform") == "mixed":
                    sample_membership = jax.nn.one_hot(
                        density_levels(
                            env.scene,
                            state.map_id,
                            state.sim.states.pos[:, 0],
                            task.map_pool_distances,
                        ),
                        levels,
                    )
                    membership = jax.nn.one_hot(
                        density_levels(
                            env.scene, state.map_id, info.terminal_pos, task.map_pool_distances
                        ),
                        levels,
                    )
                outcomes = jnp.stack(
                    [
                        info.done,
                        info.done & info.success,
                        info.done & info.collision,
                        info.done & ~info.terminated & ~info.success,
                        jnp.ones_like(info.done),
                    ],
                    axis=-1,
                ).astype(jnp.float32)
                level_stats = membership.T @ outcomes
                level_stats = level_stats.at[:, -1].set(jnp.sum(sample_membership, axis=0))
            else:
                level_stats = jnp.zeros((0, 5), jnp.float32)
            return (next_state, key, actor_norm, critic_norm), (
                transition,
                statistics,
                jnp.mean(components, axis=0),
                level_stats,
                diagnostics,
            )

        (
            (state, key, actor_norm, critic_norm),
            (transitions, episode_stats, components, level_stats, diagnostics),
        ) = jax.lax.scan(
            collect, (state, agent.rng, agent.actor_norm, agent.critic_norm), None, length=horizon
        )
        return Rollout(
            state,
            key,
            actor_norm,
            critic_norm,
            jax.tree.map(jax.lax.stop_gradient, transitions),
            episode_stats,
            components,
            level_stats,
            diagnostics,
        )

    return rollout


def make_update(
    env: ToFEnv, actor: MLP, critic: MLP, cfg: dict[str, Any]
) -> Callable[[Agent, EnvState], tuple[Agent, EnvState, dict[str, jax.Array]]]:
    """Build PPO while preserving either rollout-frozen or online features."""
    aligned = ppo_variant(cfg) != "legacy"
    reference = ppo_variant(cfg) == "rsl_reference"
    online = normalization_timing(cfg) == "online"
    std_bounds = action_std_bounds(cfg)
    normalization_until = cfg.get("normalization_until", 100_000_000 if aligned else None)
    rollout = make_rollout(env, actor, critic, cfg)
    horizon = int(cfg.get("num_steps", 120))
    minibatches = int(cfg.get("num_minibatches", 32))
    epochs = int(cfg.get("update_epochs", cfg.get("epochs", 5)))
    gamma, lam = float(cfg.get("gamma", 0.99)), float(cfg.get("gae_lambda", 0.95))
    clip = float(cfg.get("clip_coef", cfg.get("clip", 0.2)))
    entropy_coef = float(cfg.get("entropy_coef", 0.005))
    value_coef = float(cfg.get("value_coef", 1.0))
    desired_kl = float(cfg.get("desired_kl", 0.01))
    batch_size = env.num_envs * horizon
    if batch_size % minibatches:
        raise ValueError("num_envs × num_steps must be divisible by num_minibatches")
    if aligned and batch_size < 2:
        raise ValueError("RSL-aligned advantage normalization requires at least two samples")

    def update(agent: Agent, state: EnvState) -> tuple[Agent, EnvState, dict[str, jax.Array]]:
        actor_norm, critic_norm = agent.actor_norm, agent.critic_norm
        old_logstd = exploration_logstd(agent.train.params)
        collected = rollout(agent, state)
        state, key = collected.state, collected.rng
        next_actor_norm, next_critic_norm = collected.actor_norm, collected.critic_norm
        transitions, episode_stats = collected.transitions, collected.episode_stats
        adv, returns = advantages(
            transitions.rewards,
            transitions.values,
            transitions.next_values,
            transitions.done,
            gamma,
            lam,
        )
        if aligned:
            adv = normalize_advantages(adv)
        data = (*transitions[:5], adv, returns, transitions.means)
        flat = jax.tree.map(lambda x: x.reshape((batch_size, *x.shape[2:])), data)
        if reference:
            key, shuffle_key = jax.random.split(key)
            shared_indices = jax.random.permutation(shuffle_key, batch_size).reshape(
                (minibatches, -1)
            )

        def epoch(
            carry: tuple[TrainState, jax.Array, jax.Array], _
        ) -> tuple[tuple[TrainState, jax.Array, jax.Array], jax.Array]:
            train, key, lr = carry
            if reference:
                indices = shared_indices
            else:
                key, shuffle_key = jax.random.split(key)
                indices = jax.random.permutation(shuffle_key, batch_size).reshape((minibatches, -1))

            def minibatch(
                carry: tuple[TrainState, jax.Array], indices: jax.Array
            ) -> tuple[tuple[TrainState, jax.Array], jax.Array]:
                train, lr = carry
                obs, critic_obs, actions, old_logprob, old_value, advantage, target, old_mean = (
                    x[indices] for x in flat
                )
                if not aligned:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

                def loss_fn(params: dict[str, Any]) -> tuple[jax.Array, tuple[jax.Array, ...]]:
                    features = obs if online else actor_norm.normalize(obs)
                    mean = actor.apply(params["actor"], features)
                    logstd = exploration_logstd(params)
                    logprob = gaussian_logprob(mean, logstd, actions)
                    logratio = logprob - old_logprob
                    ratio = jnp.exp(logratio)
                    policy_loss = -jnp.mean(
                        jnp.minimum(
                            ratio * advantage, jnp.clip(ratio, 1 - clip, 1 + clip) * advantage
                        )
                    )
                    critic_features = critic_obs if online else critic_norm.normalize(critic_obs)
                    value = critic.apply(params["critic"], critic_features)[..., 0]
                    clipped_value = old_value + jnp.clip(value - old_value, -clip, clip)
                    value_loss = jnp.mean(
                        jnp.maximum((value - target) ** 2, (clipped_value - target) ** 2)
                    )
                    entropy = jnp.sum(logstd + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
                    kl = (
                        gaussian_kl(old_mean, old_logstd, mean, logstd)
                        if aligned
                        else jnp.mean((ratio - 1) - logratio)
                    )
                    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
                    return loss, (policy_loss, value_loss, entropy, kl)

                (_, statistics), gradients = jax.value_and_grad(loss_fn, has_aux=True)(train.params)
                if aligned:
                    lr = adaptive_learning_rate(lr, statistics[-1], desired_kl)
                updates, opt_state = train.tx.update(gradients, train.opt_state, train.params)
                params = optax.apply_updates(train.params, jax.tree.map(lambda x: x * lr, updates))
                params = project_action_std(params, std_bounds)
                train = train.replace(step=train.step + 1, params=params, opt_state=opt_state)
                if not aligned:
                    kl = statistics[-1]
                    lr = jnp.where(
                        kl > desired_kl * 2,
                        jnp.maximum(1e-5, lr / 1.5),
                        jnp.where(kl < desired_kl / 2, jnp.minimum(1e-3, lr * 1.5), lr),
                    )
                return (train, lr), jnp.array(statistics)

            (train, lr), losses = jax.lax.scan(minibatch, (train, lr), indices)
            return (train, key, lr), losses.mean(axis=0)

        (train, key, lr), losses = jax.lax.scan(
            epoch, (agent.train, key, agent.lr), None, length=epochs
        )
        agent = agent.replace(
            train=train,
            rng=key,
            lr=lr,
            actor_norm=(
                next_actor_norm
                if online
                else update_normalizer(actor_norm, transitions.obs, normalization_until)
            ),
            critic_norm=(
                next_critic_norm
                if online
                else update_normalizer(critic_norm, transitions.critic_obs, normalization_until)
            ),
        )
        episode_totals = episode_stats.sum(axis=0)
        if getattr(getattr(env, "cfg", None), "map_mode", "legacy") == "fixed_pool":
            window_success = episode_totals[1] / jnp.maximum(episode_totals[0], 1)
        elif hasattr(state, "recent_outcomes") and hasattr(state, "episode_count"):
            window_success = jnp.sum(state.recent_outcomes) / jnp.maximum(
                1, jnp.minimum(state.episode_count, 100)
            )
        else:
            window_success = episode_totals[1] / jnp.maximum(episode_totals[0], 1)
        return (
            agent,
            state,
            {
                "episode_stats": episode_totals,
                "curriculum_success_rate": window_success,
                "losses": losses.mean(axis=0),
                "mean_step_reward": transitions.rewards.mean(),
                "reward_components": collected.reward_components.mean(axis=0),
                "level_stats": collected.level_stats.sum(axis=0),
                "lr": lr,
                "action_std": jnp.exp(exploration_logstd(train.params)).mean(),
                "action_std_channels": jnp.exp(exploration_logstd(train.params)),
                "minimum_action_std": jnp.min(jnp.exp(exploration_logstd(train.params))),
                "yaw_saturation": jnp.mean(jnp.abs(jnp.tanh(transitions.actions[..., 2])) >= 0.99),
                "yaw_mean_saturation": jnp.mean(
                    jnp.abs(jnp.tanh(transitions.means[..., 2])) >= 0.99
                ),
                "yaw_sample_abs": jnp.mean(jnp.abs(jnp.tanh(transitions.actions[..., 2]))),
                "yaw_mean_abs": jnp.mean(jnp.abs(jnp.tanh(transitions.means[..., 2]))),
                "yaw_raw_mean_abs": jnp.mean(jnp.abs(transitions.means[..., 2])),
                **{
                    name: (
                        jnp.max(collected.diagnostics[:, index])
                        if name.endswith("identity_error")
                        else (
                            jnp.sum(collected.diagnostics[:, index])
                            / jnp.maximum(jnp.sum(collected.diagnostics[:, 8]), 1e-12)
                            if name == "yaw_rate_abs_rad_s"
                            else (
                                jnp.sum(collected.diagnostics[:, index])
                                / jnp.maximum(jnp.sum(collected.diagnostics[:, 16]), 1e-12)
                                if name in NAVIGATION_SCENE_DIAGNOSTIC_NAMES
                                else jnp.mean(collected.diagnostics[:, index])
                            )
                        )
                    )
                    for index, name in enumerate(ROLLOUT_DIAGNOSTIC_NAMES)
                },
                "finite_parameters": jnp.all(
                    jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(train.params)])
                ),
            },
        )

    return jax.jit(update, donate_argnums=(0, 1))


def source_hash() -> str:
    """Hash the task, simulator, dynamics and controller source used for this run."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    for folder in (root / "tof", root / "dynamics", root / "sim", root / "control"):
        for path in sorted(folder.rglob("*.py")):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def save_training_snapshot(
    output: Path,
    iteration: int,
    transitions: int,
    checkpoint_payload: dict[str, Any] | None,
    export_pair: Callable[[], None],
    *,
    keep_policy_history: bool = False,
) -> dict[str, Any]:
    """Preserve resumable state first; an export parity error is recoverable.

    Filesystem, serialization and unexpected programming errors propagate. Only
    the explicit deployment parity exception keeps training alive with the last
    verified NPZ/PT pair and a visible failure event/status file.
    """
    if checkpoint_payload is not None:
        temporary = output / "checkpoint.tmp"
        temporary.write_bytes(serialization.msgpack_serialize(checkpoint_payload))
        temporary.replace(output / "checkpoint.msgpack")
    previous_iteration = None
    previous_npz = output / "policy.npz"
    if previous_npz.is_file():
        with np.load(previous_npz, allow_pickle=False) as archive:
            previous_iteration = json.loads(str(archive["metadata"])).get("iteration")
    status = {
        "status": "ok",
        "checkpoint_iteration": iteration if checkpoint_payload is not None else None,
        "policy_iteration": iteration,
        "requested_iteration": iteration,
        "transitions": transitions,
    }
    try:
        export_pair()
    except PolicyExportError as error:
        status.update(
            status="failed",
            policy_iteration=previous_iteration,
            error=str(error),
            error_type=type(error).__name__,
        )
        event = {"event": "policy_export_failed", **status}
        with (output / "events.jsonl").open("a") as events:
            events.write(json.dumps(event) + "\n")
            events.flush()
        print(json.dumps(event), flush=True)
    else:
        if keep_policy_history:
            for suffix in ("npz", "pt"):
                snapshot = output / "policies" / f"policy_{iteration:06d}.{suffix}"
                snapshot.parent.mkdir(exist_ok=True)
                shutil.copy2(output / f"policy.{suffix}", snapshot)
    temporary = output / "export-status.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(output / "export-status.json")
    return status


def main() -> None:
    """Train PPO, save portable actors, and preserve complete resume checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/training.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--warm-start", help="Load PPO optimizer/policy/normalizers; start fresh environments"
    )
    parser.add_argument("--resume", help="Full training checkpoint.msgpack, including Adam and RNG")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard events")
    parser.add_argument("--tensorboard-interval", type=int, help="Log every N PPO updates")
    parser.add_argument(
        "--tensorboard-seconds",
        type=float,
        help="Minimum seconds between scalar records (default: 10; 0 disables time throttling)",
    )
    parser.add_argument("--tensorboard-flush-seconds", type=float, help="Event queue flush period")
    parser.add_argument(
        "--benchmark", action="store_true", help="Skip eval; measure full PPO updates"
    )
    args = parser.parse_args()
    if args.resume and args.warm_start:
        parser.error("Choose either --resume or --warm-start")
    raw = load_config(args.config)
    cfg = dict(raw.get("training", {}))
    cfg.setdefault("ppo_variant", "legacy")
    cfg.setdefault("normalization_timing", normalization_timing(cfg))
    ppo_variant(cfg)
    normalization_timing(cfg)
    schedule = curriculum_schedule(cfg)
    environment = env_config(raw.get("environment", {}))
    for key in ("num_envs", "iterations", "num_steps", "seed"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.smoke:
        cfg.update(num_envs=32, iterations=3, num_steps=16, num_minibatches=4, update_epochs=2)
    num_envs = cfg.get("num_envs", 8192 if jax.default_backend() == "gpu" else 32)
    if isinstance(num_envs, dict):
        num_envs = num_envs["gpu" if jax.default_backend() == "gpu" else "cpu"]
    cfg["num_envs"] = int(num_envs)
    iterations = int(cfg.get("iterations", 1000))
    seed = int(cfg.get("seed", 42))
    if min(int(num_envs), iterations, int(cfg.get("num_steps", 120))) < 1:
        parser.error("num-envs, iterations and num-steps must be positive")
    batch = int(num_envs) * int(cfg.get("num_steps", 120))
    budget = cfg.get("max_transitions")
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, int) or budget < 1
    ):
        parser.error("max_transitions must be a positive integer")
    if budget is not None and iterations * batch > budget:
        parser.error("Requested PPO transitions exceed max_transitions")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    from crazyflow.tof.env import ToFEnv

    resume_payload = (
        serialization.msgpack_restore(Path(args.resume).read_bytes()) if args.resume else None
    )
    start_iteration = int(resume_payload["iteration"]) if resume_payload is not None else 0
    if resume_payload is not None:
        if env_config(
            resume_payload["env_config"]
        ).to_dict() != environment.to_dict() or invariant_training_config(
            resume_payload["training_config"]
        ) != invariant_training_config(cfg):
            raise ValueError(
                "Resume requires identical environment, batch size and PPO configuration"
            )
        if start_iteration >= iterations:
            raise ValueError("Resume target --iterations must exceed the saved iteration")
        simulation_config = resume_environment_config(environment, resume_payload)
    else:
        simulation_config = curriculum_environment(environment, schedule, 0)
    env = ToFEnv(
        simulation_config,
        num_envs=int(num_envs),
        device="gpu" if jax.default_backend() == "gpu" else "cpu",
    )
    agent, actor, critic = make_agent(
        seed, environment.observation_size, environment.critic_observation_size, cfg
    )
    warm_start = None
    if args.warm_start:
        restored = serialization.msgpack_restore(Path(args.warm_start).read_bytes())
        agent = serialization.from_state_dict(agent, restored["agent"])
        previous = restored["training_config"]
        previous_envs = previous["num_envs"]
        if isinstance(previous_envs, dict):
            previous_envs = previous_envs["gpu" if jax.default_backend() == "gpu" else "cpu"]
        warm_start = {
            "checkpoint_sha256": hashlib.sha256(Path(args.warm_start).read_bytes()).hexdigest(),
            "iterations": int(restored["iteration"]),
            "transitions": int(restored["iteration"]) * int(previous_envs) * previous["num_steps"],
        }
    stage_index = curriculum_stage(schedule, 0)
    stage_history = []
    if resume_payload is not None:
        warm_start = resume_payload.get("warm_start")
        agent = serialization.from_state_dict(agent, resume_payload["agent"])
        state = env.reset(jax.random.PRNGKey(seed + 1))
        state = serialization.from_state_dict(state, resume_payload["env_state"])
        env.restore_runtime(resume_payload["env_runtime"])
        stage_index = resume_payload.get(
            "curriculum_stage", curriculum_stage(schedule, max(start_iteration - 1, 0))
        )
        stage_history = list(resume_payload.get("curriculum_history", []))
    elif schedule:
        key, reset_key = jax.random.split(agent.rng)
        agent = agent.replace(rng=key)
        state = env.reset(reset_key)
        stage_history.append(
            curriculum_reset_record(
                schedule,
                stage_index,
                0,
                int(num_envs),
                np.asarray(reset_key).tolist(),
                env.runtime_state(),
            )
        )
    else:
        state = env.reset(jax.random.PRNGKey(seed + 1))
    if cfg.get("init_at_random_episode_length", False) and not args.resume:
        key, episode_key = jax.random.split(agent.rng)
        agent = agent.replace(rng=key)
        state = randomize_initial_episode_lengths(state, episode_key, environment.max_episode_steps)
    # Seed empirical moments with an untrained random rollout, including motion and
    # action history. An initial stationary frame has zero variance in those inputs.
    # This calibration collects no policy gradients and is excluded from PPO steps.
    if normalization_timing(cfg) == "rollout" and not args.resume and not args.warm_start:

        @jax.jit
        def calibrate(
            state: EnvState, actor_norm: Moments, critic_norm: Moments, key: jax.Array
        ) -> tuple[EnvState, Moments, Moments, jax.Array]:
            def one(
                carry: tuple[EnvState, Moments, Moments, jax.Array], _
            ) -> tuple[tuple[EnvState, Moments, Moments, jax.Array], None]:
                state, actor_norm, critic_norm, key = carry
                key, subkey = jax.random.split(key)
                state, _ = env.step(state, jax.random.normal(subkey, (int(num_envs), 4)))
                return (
                    state,
                    actor_norm.update(state.obs),
                    critic_norm.update(state.critic_obs),
                    key,
                ), None

            return jax.lax.scan(
                one,
                (state, actor_norm, critic_norm, key),
                None,
                length=int(cfg.get("num_steps", 120)),
            )[0]

        state, anorm, cnorm, key = calibrate(state, agent.actor_norm, agent.critic_norm, agent.rng)
        agent = agent.replace(actor_norm=anorm, critic_norm=cnorm, rng=key)
    update = make_update(env, actor, critic, cfg)
    tensorboard_options = {
        "enabled": bool(cfg.get("tensorboard", True)) and not args.no_tensorboard,
        "interval": (
            args.tensorboard_interval
            if args.tensorboard_interval is not None
            else int(cfg.get("tensorboard_interval", 1))
        ),
        "interval_seconds": (
            args.tensorboard_seconds
            if args.tensorboard_seconds is not None
            else float(cfg.get("tensorboard_seconds", 10.0))
        ),
        "flush_seconds": (
            args.tensorboard_flush_seconds
            if args.tensorboard_flush_seconds is not None
            else float(cfg.get("tensorboard_flush_seconds", 10.0))
        ),
    }
    metadata = {
        "env_config": env.effective_config(),
        "requested_env_config": environment.to_dict(),
        "curriculum_schedule": schedule,
        "curriculum_stage": stage_index,
        "curriculum_history": stage_history,
        "training_config": cfg,
        "hidden_dims": cfg.get("hidden_dims", [256, 256, 128, 64]),
        "obs_dim": environment.observation_size,
        "critic_obs_dim": environment.critic_observation_size,
        "seed": seed,
        "num_envs": int(num_envs),
        "device": str(jax.devices()),
        "source_sha256": source_hash(),
        "algorithm": "PPO",
        "warm_start": warm_start,
        "physics_gradients": False,
        "ppo_semantics": ppo_semantics(cfg),
        "tensorboard": {
            **tensorboard_options,
            "directory": str(output / "tensorboard"),
            "step_unit": (
                NAVIGATION_STEP_UNIT if environment.reward_profile == "navigation" else "updates"
            ),
            "metric_semantics": (
                NAVIGATION_METRIC_SEMANTICS
                if environment.reward_profile == "navigation"
                else METRIC_SEMANTICS
            ),
        },
        "research_commit": "595b426",
        "official_experiments_commit": "203ad4e31b9380fec985f17008bb7a68ad5cf768",
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                "devices": metadata["device"],
                "envs": num_envs,
                "transitions_per_update": batch,
                "iterations": iterations,
            }
        ),
        flush=True,
    )
    durations = []
    last_export_status = None
    export_validation_failures = 0
    t0 = time.perf_counter()
    save_every = int(cfg.get("save_interval", 25))
    save_seconds = cfg.get("save_seconds")
    if save_seconds is not None and (not np.isfinite(save_seconds) or save_seconds <= 0):
        raise ValueError("save_seconds must be positive and finite")
    last_snapshot_time = t0
    with (
        TrainingLogger(
            output / "tensorboard",
            **tensorboard_options,
            reward_profile=environment.reward_profile,
            map_distances=(
                tuple(environment.map_pool_distances)
                if environment.map_mode == "fixed_pool"
                else ()
            ),
            purge_step=(
                start_iteration * int(cfg.get("num_steps", 120)) + 1
                if environment.reward_profile == "navigation"
                else start_iteration + 1
            )
            if args.resume
            else None,
        ) as tensorboard,
        (output / "training.jsonl").open("a") as log,
    ):
        tensorboard.write_config(metadata)
        for iteration in range(start_iteration, iterations):
            begin = time.perf_counter()
            next_stage = curriculum_stage(schedule, iteration)
            if next_stage != stage_index:
                env, agent, state, stage_index, event = start_curriculum_stage(
                    environment,
                    schedule,
                    iteration,
                    agent,
                    int(num_envs),
                    "gpu" if jax.default_backend() == "gpu" else "cpu",
                    ToFEnv,
                    env.effective_config()["model_params"],
                )
                stage_history.append(event)
                print(json.dumps(stage_history[-1]), flush=True)
                update = make_update(env, actor, critic, cfg)
            compute_begin = time.perf_counter()
            agent, state, metrics = update(agent, state)
            host = jax.device_get(metrics)
            compute_seconds = time.perf_counter() - compute_begin
            if not bool(host["finite_parameters"]) or not float(host["minimum_action_std"]) > 0:
                raise FloatingPointError("PPO produced non-finite parameters or a nonpositive std")
            if environment.map_mode == "fixed_pool":
                changed = False
            else:
                state, changed = env.maybe_regenerate(state)
            if changed:
                update = make_update(env, actor, critic, cfg)
                runtime = env.runtime_state()
                if schedule:
                    stage_history.append(
                        {
                            "event": "map_maintenance",
                            "stage": stage_index,
                            "completed_iterations": iteration + 1,
                            "map_generation": runtime["generation"],
                            "active_map": runtime["active_map"],
                            "last_map_change": runtime["map_changes"][-1:] or None,
                        }
                    )
                print(
                    json.dumps({"map_maintenance_iteration": iteration + 1, "runtime": runtime}),
                    flush=True,
                )
            duration = time.perf_counter() - begin
            durations.append(duration)
            episodes, successes, collisions, returns, lengths = host["episode_stats"][:5]
            instabilities, died, timeouts = host["episode_stats"][5:]
            p_loss, v_loss, entropy, kl = host["losses"]
            elapsed = time.perf_counter() - t0
            record = {
                "iteration": iteration + 1,
                "environment_steps": (iteration + 1) * int(cfg.get("num_steps", 120)),
                "transitions": (iteration + 1) * batch,
                "seconds": elapsed,
                "update_seconds": duration,
                "collection_and_learning_seconds": compute_seconds,
                "samples_per_second": batch / duration,
                "end_to_end_samples_per_second": (iteration + 1 - start_iteration)
                * batch
                / elapsed,
                "episodes": int(episodes),
                "success_rate": float(successes / max(episodes, 1)),
                "curriculum_success_rate": float(host["curriculum_success_rate"]),
                "collision_rate": float(collisions / max(episodes, 1)),
                "instability_rate": float(instabilities / max(episodes, 1)),
                "died_rate": float(died / max(episodes, 1)),
                "timeout_rate": float(timeouts / max(episodes, 1)),
                "episode_return": float(returns / max(episodes, 1)),
                "episode_length": float(lengths / max(episodes, 1)),
                "step_reward": float(np.sum(host["reward_components"])),
                "policy_loss": float(p_loss),
                "value_loss": float(v_loss),
                "entropy": float(entropy),
                "kl": float(kl),
                "lr": float(host["lr"]),
                "action_std": float(host["action_std"]),
                "minimum_action_std": float(host["minimum_action_std"]),
                "yaw_saturation": float(host["yaw_saturation"]),
                **{
                    name: float(host[name])
                    for name in (
                        "yaw_mean_saturation",
                        "yaw_sample_abs",
                        "yaw_mean_abs",
                        "yaw_raw_mean_abs",
                        "reward_identity_error",
                    )
                },
            }
            if host["smooth_diagnostics_available"]:
                record.update({name: float(host[name]) for name in ROLLOUT_DIAGNOSTIC_NAMES[:5]})
            if host["yaw_rate_valid_fraction"] > 0:
                record["yaw_rate_abs_rad_s"] = float(host["yaw_rate_abs_rad_s"])
            if host["navigation_diagnostics_valid_fraction"] > 0:
                record.update(
                    {name: float(host[name]) for name in NAVIGATION_SCENE_DIAGNOSTIC_NAMES}
                )
            record.update(
                {
                    f"action_std_{channel}": float(value)
                    for channel, value in zip(
                        ("roll", "pitch", "yaw", "thrust"), host["action_std_channels"]
                    )
                }
            )
            if stage_index is not None:
                record.update(
                    curriculum_stage=stage_index,
                    stage_update=iteration - schedule[stage_index]["start_iteration"] + 1,
                )
            record.update(
                obstacle_min_distance=env.cfg.obstacle_min_distance,
                hover_hold_seconds=env.cfg.hover_hold_seconds,
                reward_speed_excess=env.cfg.reward_speed_excess,
                reward_speed_match=env.cfg.reward_speed_match,
                map_generation=env._generation,
            )
            record.update(
                {
                    f"reward_{name}": float(value)
                    for name, value in zip(
                        reward_names(environment.reward_profile), host["reward_components"]
                    )
                }
            )
            for level, stats in enumerate(host["level_stats"]):
                count = max(float(stats[0]), 1.0)
                record.update(
                    {
                        f"level_{level}_episodes": int(stats[0]),
                        f"level_{level}_success_rate": float(stats[1] / count),
                        f"level_{level}_collision_rate": float(stats[2] / count),
                        f"level_{level}_timeout_rate": float(stats[3] / count),
                        f"level_{level}_sample_share": float(stats[4] / batch),
                    }
                )
            if not all(np.isfinite(x) for x in record.values()):
                raise FloatingPointError(f"Non-finite training metrics: {record}")
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            tensorboard.log_update(
                record, host["reward_components"], final=iteration + 1 == iterations
            )
            if (
                iteration == start_iteration
                or (iteration + 1) % save_every == 0
                or (
                    save_seconds is not None
                    and time.perf_counter() - last_snapshot_time >= save_seconds
                )
                or iteration + 1 == iterations
            ):
                meta = {
                    **metadata,
                    "iteration": iteration + 1,
                    "transitions": (iteration + 1) * batch,
                    "env_config": env.effective_config(),
                    "env_initial_config": env.effective_config(),
                    "env_runtime": env.runtime_state(),
                    "curriculum_stage": stage_index,
                    "curriculum_history": stage_history,
                }
                checkpoint_payload = None
                if not args.benchmark:
                    checkpoint_payload = {
                        "agent": serialization.to_state_dict(agent),
                        "env_state": serialization.to_state_dict(state),
                        "env_runtime": env.runtime_state(),
                        "iteration": iteration + 1,
                        "env_config": environment.to_dict(),
                        "env_initial_config": env.effective_config(),
                        "training_config": cfg,
                        "warm_start": warm_start,
                        "curriculum_stage": stage_index,
                        "curriculum_history": stage_history,
                    }
                last_export_status = save_training_snapshot(
                    output,
                    iteration + 1,
                    (iteration + 1) * batch,
                    checkpoint_payload,
                    lambda: save_policy_pair(
                        output,
                        meta,
                        agent.train.params["actor"],
                        agent.actor_norm,
                        exploration_logstd(agent.train.params),
                        std=agent.train.params.get("std"),
                        critic_params=agent.train.params["critic"],
                        critic_moments=agent.critic_norm,
                    ),
                    keep_policy_history=bool(cfg.get("keep_policy_history", False))
                    and not args.benchmark,
                )
                export_validation_failures += last_export_status["status"] == "failed"
                last_snapshot_time = time.perf_counter()
    result = {
        **metadata,
        "env_config": env.effective_config(),
        "env_initial_config": env.effective_config(),
        "env_runtime": env.runtime_state(),
        "curriculum_stage": stage_index,
        "curriculum_history": stage_history,
        "iterations": iterations,
        "transitions": iterations * batch,
        "wall_seconds": time.perf_counter() - t0,
        "policy_export": last_export_status,
        "export_validation_failures": export_validation_failures,
        "first_update_seconds": durations[0],
        "steady_update_seconds": float(np.median(durations[1:] or durations)),
        "steady_samples_per_second": batch / float(np.median(durations[1:] or durations)),
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if not args.benchmark:
        import matplotlib.pyplot as plt

        records = [
            json.loads(line) for line in (output / "training.jsonl").read_text().splitlines()
        ]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, key in zip(
            axes.flat, ["episode_return", "success_rate", "collision_rate", "value_loss"]
        ):
            ax.plot([r["transitions"] for r in records], [r[key] for r in records])
            ax.set(xlabel="Transitions", ylabel=key)
            ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / "training.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
