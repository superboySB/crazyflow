"""Pure schedule/serialization tests: no ToF simulator, PPO update or CLI runs."""

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization, struct

from crazyflow.tof.config import EnvConfig
from crazyflow.tof.train import (
    curriculum_environment,
    curriculum_schedule,
    curriculum_stage,
    invariant_training_config,
    resume_environment_config,
    start_curriculum_stage,
)


def schedule() -> list[dict[str, Any]]:
    """Use short boundaries so toy resume checks exercise every transition."""
    return curriculum_schedule(
        {
            "curriculum_schedule": [
                {"start_iteration": 0, "environment": {"obstacle_min_distance": 1.5}},
                {"start_iteration": 2, "environment": {"obstacle_min_distance": 0.8}},
                {
                    "start_iteration": 4,
                    "environment": {"hover_hold_seconds": 2.0, "reward_speed_match": 0.2},
                },
            ]
        }
    )


def test_schedule_selects_boundaries_before_the_next_update():
    stages = curriculum_schedule(
        {
            "curriculum_schedule": [
                {"start_iteration": 0, "environment": {"obstacle_min_distance": 1.5}},
                {"start_iteration": 2, "environment": {"obstacle_min_distance": 0.8}},
                {
                    "start_iteration": 4,
                    "environment": {
                        "obstacle_min_distance": 0.4,
                        "hover_hold_seconds": 2.0,
                        "reward_speed_excess": 0.6,
                        "reward_speed_match": 0.2,
                    },
                },
            ]
        }
    )
    assert [s["start_iteration"] for s in stages] == [0, 2, 4]
    assert [curriculum_stage(stages, i) for i in (0, 1, 2, 3, 4)] == [
        0,
        0,
        1,
        1,
        2,
    ]
    original = EnvConfig(model_params={"mass": 0.0434})
    final = curriculum_environment(original, stages, 5)
    assert final.obstacle_min_distance == 0.4
    assert final.hover_hold_seconds == 2.0
    assert final.reward_speed_excess == 0.6
    assert final.reward_speed_match == 0.2
    changed = {k for k, v in final.to_dict().items() if v != original.to_dict()[k]}
    assert changed == {
        "obstacle_min_distance",
        "hover_hold_seconds",
        "reward_speed_excess",
        "reward_speed_match",
    }


@pytest.mark.parametrize(
    "bad",
    [
        [],
        {},
        [{"start_iteration": 1, "environment": {"hover_hold_seconds": 1}}],
        [{"start_iteration": True, "environment": {"hover_hold_seconds": 1}}],
        [{"start_iteration": 0.0, "environment": {"hover_hold_seconds": 1}}],
        [{"start_iteration": 0, "environment": {}}],
        [{"start_iteration": 0, "environment": {"model_params": {"mass": 0.05}}}],
        [{"start_iteration": 0, "environment": {"map_seed": 13}}],
        [{"start_iteration": 0, "environment": {"hover_hold_seconds": -1}}],
        [{"start_iteration": 0, "environment": {"obstacle_min_distance": 0}}],
        [{"start_iteration": 0, "environment": {"reward_speed_match": float("nan")}}],
        [{"start_iteration": 0, "environment": {"hover_hold_seconds": True}}],
        [
            {"start_iteration": 0, "environment": {"hover_hold_seconds": 0}},
            {"start_iteration": 0, "environment": {"hover_hold_seconds": 1}},
        ],
        [
            {"start_iteration": 0, "environment": {"hover_hold_seconds": 0}},
            {"start_iteration": 3, "environment": {"hover_hold_seconds": 1}},
            {"start_iteration": 2, "environment": {"hover_hold_seconds": 2}},
        ],
    ],
)
def test_invalid_schedule_rejected_before_any_environment_exists(bad: Any):
    with pytest.raises(ValueError):
        curriculum_schedule({"curriculum_schedule": bad})


def test_no_schedule_preserves_old_config_and_cumulative_overrides():
    original = EnvConfig()
    assert curriculum_schedule({}) == []
    assert curriculum_schedule({"curriculum_schedule": None}) == []
    assert curriculum_stage([], 900) is None
    assert curriculum_environment(original, [], 900) == original
    assert invariant_training_config({}) == invariant_training_config({"curriculum_schedule": None})
    later = curriculum_environment(original, schedule(), 4)
    assert later.obstacle_min_distance == 0.8
    assert later.hover_hold_seconds == 2.0
    with pytest.raises(ValueError, match="nonnegative"):
        curriculum_stage(schedule(), -1)


@struct.dataclass
class ToyAgent:
    """Array counters stand in for unchanged Adam and observation statistics."""

    rng: jax.Array
    optimizer: jax.Array
    normalizers: jax.Array


class ToyEnvironment:
    """Record construction/reset and synthetic map changes without any physics."""

    def __init__(self, config: EnvConfig, num_envs: int, device: str):
        """Store the initial constructor independently of runtime map settings."""
        self.config = self.cfg = config
        self.num_envs = num_envs
        assert device == "cpu"
        self.generation = 0
        self.map_changes = []

    def reset(self, key: jax.Array) -> dict[str, Any]:
        """Record a reset key without sampling or simulating anything."""
        return {"reset_key": np.asarray(key), "steps": 0}

    def runtime_state(self) -> dict[str, Any]:
        """Represent synthetic map mutations with the production payload keys."""
        return {
            "config": self.cfg.to_dict(),
            "generation": self.generation,
            "active_map": 1,
            "map_changes": self.map_changes,
        }

    def restore_runtime(self, values: dict[str, Any]) -> None:
        """Restore only the toy map counters and adaptive task settings."""
        self.cfg = EnvConfig(**values["config"])
        self.generation = values["generation"]
        self.map_changes = values["map_changes"]


def test_stage_reset_changes_only_rng_and_task_environment():
    original = EnvConfig(model_params_path="mutable.toml")
    agent = ToyAgent(jax.random.PRNGKey(12), jnp.array([7, 8]), jnp.array([9, 10]))
    env, following, state, index, record = start_curriculum_stage(
        original, schedule(), 2, agent, 3, "cpu", ToyEnvironment, {"mass": 0.0434}
    )
    assert following.optimizer is agent.optimizer
    assert following.normalizers is agent.normalizers
    expected_rng, expected_reset = jax.random.split(agent.rng)
    np.testing.assert_array_equal(following.rng, expected_rng)
    np.testing.assert_array_equal(state["reset_key"], expected_reset)
    assert index == 1 and env.config.obstacle_min_distance == 0.8
    assert env.config.map_seed == original.map_seed
    assert env.config.model_params == {"mass": 0.0434}
    assert env.config.model_params_path is None
    assert record["reset_envs"] == 3 and record["next_update"] == 3
    assert record["map_generation"] == 0


@pytest.mark.parametrize("split", [1, 2, 3, 4, 5])
def test_toy_msgpack_resume_matches_continuous_at_and_between_boundaries(split: int):
    stages = schedule()
    # YAML training recipes provide these vectors as msgpack-compatible lists.
    values = EnvConfig(model_params_path="changed-after-save.toml").to_dict()
    for key in ("crazyrl_inertia", "crazyrl_com"):
        values[key] = list(values[key])
    original = EnvConfig(**values)
    physics = {"mass": 0.0434}

    def run(stop: int, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        agent = ToyAgent(jax.random.PRNGKey(42), jnp.array([0]), jnp.array([0]))
        if payload is None:
            env, agent, state, index, event = start_curriculum_stage(
                original, stages, 0, agent, 2, "cpu", ToyEnvironment, physics
            )
            history, start = [event], 0
        else:
            env = ToyEnvironment(resume_environment_config(original, payload), 2, "cpu")
            env.restore_runtime(payload["env_runtime"])
            agent = serialization.from_state_dict(agent, payload["agent"])
            state, index = payload["env_state"], payload["curriculum_stage"]
            history, start = list(payload["curriculum_history"]), payload["iteration"]
        for iteration in range(start, stop):
            if curriculum_stage(stages, iteration) != index:
                env, agent, state, index, event = start_curriculum_stage(
                    original, stages, iteration, agent, 2, "cpu", ToyEnvironment, physics
                )
                history.append(event)
            # These are counter updates, not a policy network, loss or optimizer.
            agent = agent.replace(
                rng=jax.random.split(agent.rng)[0],
                optimizer=agent.optimizer + 1,
                normalizers=agent.normalizers + 2,
            )
            state["steps"] += 1
            env.generation += 1
            env.map_changes.append({"seed": env.config.map_seed + env.generation * 1009})
            env.cfg = dataclasses.replace(
                env.cfg, obstacle_min_distance=env.cfg.obstacle_min_distance * 0.9
            )
        return {
            "agent": serialization.to_state_dict(agent),
            "env_state": state,
            "env_config": original.to_dict(),
            "env_initial_config": env.config.to_dict(),
            "env_runtime": env.runtime_state(),
            "curriculum_stage": index,
            "curriculum_history": history,
            "iteration": stop,
        }

    expected = run(6)
    saved = serialization.msgpack_restore(serialization.msgpack_serialize(run(split)))
    actual = run(6, saved)
    for first, second in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(first, second)
    assert [entry["completed_iterations"] for entry in actual["curriculum_history"]] == [0, 2, 4]


def test_resume_constructor_uses_saved_initial_stage_not_mutated_runtime_config():
    initial = EnvConfig(obstacle_min_distance=1.5, model_params_path="modified.toml")
    stage = dataclasses.replace(initial, obstacle_min_distance=0.65)
    runtime = dataclasses.replace(stage, obstacle_min_distance=0.4, model_params={"mass": 0.0434})
    payload = {"env_initial_config": stage.to_dict(), "env_runtime": {"config": runtime.to_dict()}}
    restored = resume_environment_config(initial, payload)
    assert restored.obstacle_min_distance == 0.65
    assert restored.model_params == {"mass": 0.0434}
    assert restored.model_params_path is None
    del payload["env_initial_config"]
    assert resume_environment_config(initial, payload).obstacle_min_distance == 1.5
