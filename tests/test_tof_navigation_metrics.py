"""Navigation logging and per-density rollout metrics, without drone physics."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from crazyflow.tof.config import load_config
from crazyflow.tof.logging import TrainingLogger
from crazyflow.tof.rewards import NAVIGATION_REWARD_NAMES
from crazyflow.tof.runtime import rollout_metrics
from crazyflow.tof.scene import Scene
from crazyflow.tof.train import ROLLOUT_DIAGNOSTIC_NAMES, make_agent, make_rollout


class Writer:
    """Capture event API values and count final flushes."""

    def __init__(self, **options: Any) -> None:
        """Store streams independently so scalar axes can be checked exactly."""
        self.options = options
        self.scalars: dict[tuple[str, int], Any] = {}
        self.texts: dict[str, str] = {}
        self.panels: dict[str, Any] = {}
        self.flushes = self.closes = 0

    def add_scalar(self, tag: str, value: Any, step: int) -> None:
        """Store one typed scalar and its integer event step."""
        self.scalars[tag, step] = value

    def add_text(self, tag: str, value: str, _step: int) -> None:
        """Store configuration and unit documentation."""
        self.texts[tag] = value

    def add_custom_scalars(self, panels: dict[str, Any]) -> None:
        """Keep the custom-panel graph to inspect reward names."""
        self.panels = panels

    def flush(self) -> None:
        """Count final queue draining."""
        self.flushes += 1

    def close(self) -> None:
        """Count writer shutdowns."""
        self.closes += 1


def row(
    iteration: int = 1, *, seconds: float = 100.0, num_envs: int = 2080, num_steps: int = 120
) -> dict[str, Any]:
    """Build an already synchronized host summary, with two fixed levels."""
    return {
        "iteration": iteration,
        "environment_steps": iteration * num_steps,
        "transitions": iteration * num_steps * num_envs,
        "seconds": seconds,
        "episodes": 8,
        "success_rate": 0.75,
        "collision_rate": 0.125,
        "timeout_rate": 0.125,
        "instability_rate": 0.0,
        "episode_return": 16.0,
        "episode_length": 240.0,
        "policy_loss": -0.03,
        "value_loss": 2.4,
        "kl": 0.01,
        "lr": 0.0005,
        "action_std": 0.8,
        "samples_per_second": 499200.0,
        "end_to_end_samples_per_second": 450000.0,
        "level_0_episodes": 3,
        "level_0_success_rate": 2 / 3,
        "level_0_sample_share": 0.25,
        "level_1_episodes": 5,
        "level_1_success_rate": 0.8,
        "level_1_sample_share": 0.75,
        # Historical fields must not leak into the new event stream.
        "curriculum_success_rate": 0.99,
        "obstacle_min_distance": 1.5,
        "hover_hold_seconds": 1,
        "map_generation": 999,
    }


def test_navigation_logger_uses_five_rewards_and_one_environment_steps_axis(tmp_path: Path) -> None:
    """Every scalar uses per-environment policy steps, without extra time plots."""
    logger = TrainingLogger(
        tmp_path, reward_profile="navigation", map_distances=(1.5, 0.4), writer_factory=Writer
    )
    writer = logger.writer
    record = row() | {"transitions": 114_897_120_000}
    with logger:
        logger.write_config({"reward_profile": "navigation"})
        logger.log_update(record, np.array([0.3, -0.1, -0.02, -0.01, 0.8]))
    assert {step for _, step in writer.scalars} == {120}
    tags = {tag for tag, _ in writer.scalars}
    assert {f"Reward/{name}" for name in NAVIGATION_REWARD_NAMES} <= tags
    assert not any(
        tag.startswith(("Episode/", "Train/", "Curriculum/", "Metrics/")) or tag.endswith("/time")
        for tag in tags
    )
    assert len([tag for tag in tags if tag.startswith("Reward/")]) == 6
    step = 120
    assert writer.scalars["Navigation/success_rate", step] == 75
    assert writer.scalars["Navigation/collision_rate", step] == 12.5
    assert writer.scalars["Navigation/mean_episode_seconds", step] == 16
    assert writer.scalars["Level/1.5m/sample_share", step] == 25
    assert writer.scalars["Level/0.4m/sample_share", step] == 75
    np.testing.assert_allclose(writer.scalars["Level/1.5m/success_rate", step], 200 / 3)
    np.testing.assert_allclose(writer.scalars["Reward/total", step], 0.97)
    assert "Curriculum" not in writer.panels
    assert "cumulative policy steps per environment" in writer.texts["Run/metric_semantics"]
    assert "not total environment transitions" in writer.texts["Run/metric_semantics"]
    assert writer.flushes == writer.closes == 1


def test_navigation_logger_ten_second_throttle_keeps_first_and_final(tmp_path: Path) -> None:
    """Short last intervals are retained without requiring an extra training step."""
    logger = TrainingLogger(tmp_path, reward_profile="navigation", writer_factory=Writer)
    writer = logger.writer
    with logger:
        for index, seconds in enumerate((100.0, 109.9, 110.0, 119.9, 120.0, 120.1), 1):
            logger.log_update(row(index, seconds=seconds), np.zeros(5), final=index == 6)
    steps = {step for tag, step in writer.scalars if tag == "Navigation/success_rate"}
    assert steps == {index * 120 for index in [1, 3, 5, 6]}
    assert logger.episodes == 48


def test_navigation_logger_does_not_invent_success_when_level_has_no_completions(
    tmp_path: Path,
) -> None:
    """Occupancy is meaningful even when a rollout finishes no episodes at a level."""
    logger = TrainingLogger(
        tmp_path, reward_profile="navigation", map_distances=(1.5, 0.4), writer_factory=Writer
    )
    writer = logger.writer
    with logger:
        logger.log_update(row() | {"level_0_episodes": 0}, np.zeros(5))
    assert ("Level/1.5m/success_rate", 120) not in writer.scalars
    assert writer.scalars["Level/1.5m/sample_share", 120] == 25


def test_navigation_logger_rejects_legacy_reward_vector(tmp_path: Path) -> None:
    """An eleven-term vector cannot silently be mislabeled as the five-term reward."""
    with TrainingLogger(tmp_path, reward_profile="navigation", writer_factory=Writer) as logger:
        with pytest.raises(ValueError, match="selected reward profile"):
            logger.log_update(row(), np.zeros(11))


def test_navigation_logs_only_two_extra_exploration_diagnostics(tmp_path: Path) -> None:
    """Channel stds stay in JSON; TensorBoard adds only yaw std and saturation fraction."""
    logger = TrainingLogger(tmp_path, reward_profile="navigation", writer_factory=Writer)
    writer = logger.writer
    with logger:
        logger.log_update(
            row()
            | {
                "action_std_roll": 0.3,
                "action_std_pitch": 0.4,
                "action_std_yaw": 0.8,
                "action_std_thrust": 0.1,
                "yaw_saturation": 0.125,
            },
            np.zeros(5),
        )
    assert writer.scalars["Optimization/yaw_std", 120] == 0.8
    assert writer.scalars["Optimization/yaw_saturation", 120] == 0.125
    assert not any("roll_std" in tag or "pitch_std" in tag for tag, _ in writer.scalars)


def test_navigation_logs_compact_smooth_checks_and_distinguishes_yaw_commands(
    tmp_path: Path,
) -> None:
    """Eleven extra scalars expose costs and units without duplicating reward totals."""
    logger = TrainingLogger(
        tmp_path,
        reward_profile="navigation",
        map_distances=(1.5, 1.3, 1.1, 0.9, 0.7, 0.55, 0.4),
        writer_factory=Writer,
    )
    writer = logger.writer
    record = row() | {
        "action_std_yaw": 0.8,
        "yaw_saturation": 0.25,
        "yaw_mean_saturation": 0.125,
        "yaw_sample_abs": 0.6,
        "yaw_mean_abs": 0.3,
        "yaw_raw_mean_abs": 0.4,
        "yaw_rate_abs_rad_s": 0.75,
        "smooth_slew_l2": 0.8,
        "smooth_magnitude": 1.2,
        "smooth_delta_cost": -0.12,
        "smooth_magnitude_cost": -0.06,
        "smooth_identity_error": 1e-7,
        "reward_identity_error": 2e-6,
    }
    for level in range(7):
        record[f"level_{level}_episodes"] = 1
        record[f"level_{level}_success_rate"] = 1
        record[f"level_{level}_sample_share"] = 1 / 7
    with logger:
        logger.write_config({})
        logger.log_update(record, np.array([0.3, -0.1, -0.02, -0.18, 0.8]))
    values = {tag: value for (tag, _), value in writer.scalars.items()}
    assert len(values) == 46
    assert values["Optimization/yaw_saturation"] == 0.25
    assert values["Action/yaw_mean_saturation"] == 0.125
    assert values["Action/yaw_rate_abs_rad_s"] == 0.75
    np.testing.assert_allclose(
        values["Reward/smooth"], values["Smooth/delta_cost"] + values["Smooth/magnitude_cost"]
    )
    assert values["Checks/reward_identity_error"] == 2e-6
    semantics = writer.texts["Run/metric_semantics"]
    assert "fractions in [0,1]" in semantics
    assert "not separate deterministic" in semantics
    assert "before PPO timeout value compensation" in semantics
    assert "per-second" not in semantics


def test_navigation_logger_skips_missing_physical_measurements(tmp_path: Path) -> None:
    """A toy or historical summary must not invent zero physical yaw velocity."""
    logger = TrainingLogger(tmp_path, reward_profile="navigation", writer_factory=Writer)
    writer = logger.writer
    with logger:
        logger.log_update(row(), np.zeros(5))
    assert not any(
        tag.startswith(("Action/", "Smooth/", "Checks/", "Speed/", "Clearance/", "Progress/"))
        for tag, _ in writer.scalars
    )


def test_navigation_logs_seven_speed_and_esdf_diagnostics_with_physical_units(
    tmp_path: Path,
) -> None:
    """Keep meter/second values and 0–1 fractions without percent scaling or aliases."""
    logger = TrainingLogger(tmp_path, reward_profile="navigation", writer_factory=Writer)
    writer = logger.writer
    with logger:
        logger.write_config({})
        logger.log_update(
            row()
            | {
                "speed_actual_m_s": 1.2,
                "speed_target_m_s": 0.8,
                "speed_overspeed_fraction": 0.25,
                "speed_relative_error": -0.1,
                "clearance_near_fraction": 0.3,
                "clearance_nearest_surface_m": 0.42,
                "progress_capped_fraction": 0.1,
            },
            np.zeros(5),
        )
    expected = {
        "Speed/actual_m_s": 1.2,
        "Speed/target_m_s": 0.8,
        "Speed/overspeed_fraction": 0.25,
        "Speed/relative_error": -0.1,
        "Clearance/near_fraction": 0.3,
        "Clearance/nearest_surface_m": 0.42,
        "Progress/capped_fraction": 0.1,
    }
    for tag, value in expected.items():
        assert writer.scalars[tag, 120] == value
    semantics = writer.texts["Run/metric_semantics"]
    assert "target + 0.1 m/s" in semantics
    assert "does not change the reward" in semantics
    assert "signed center-to-surface distance" in semantics


@pytest.mark.parametrize("step", [2_437_440, 114_897_120_000])
def test_navigation_real_event_preserves_environment_steps_and_values(
    tmp_path: Path, step: int
) -> None:
    """Actual event protobufs retain policy steps, scalar units and int64 precision."""
    accumulator_module = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    record = row(step // 120, num_envs=2048) | {
        "environment_steps": np.int64(step),
        "speed_actual_m_s": 1.2,
        "clearance_near_fraction": 0.3,
    }
    with TrainingLogger(tmp_path, reward_profile="navigation", map_distances=(1.5, 0.4)) as logger:
        logger.write_config({"reward_profile": "navigation"})
        logger.log_update(record, np.arange(5) / 10)
    accumulator = accumulator_module.EventAccumulator(str(tmp_path)).Reload()
    tags = accumulator.Tags()["scalars"]
    assert {f"Reward/{name}" for name in NAVIGATION_REWARD_NAMES} <= set(tags)
    assert all(accumulator.Scalars(tag)[0].step == step for tag in tags)
    assert not any(tag.startswith("Curriculum/") or tag.endswith("/time") for tag in tags)
    expected = {
        "Navigation/success_rate": 75,
        "Reward/total": 1,
        "Reward/progress": 0,
        "Reward/tracking": 0.1,
        "Speed/actual_m_s": 1.2,
        "Clearance/near_fraction": 0.3,
        "Performance/update_fps": 499200,
        "Performance/end_to_end_fps": 450000,
    }
    for tag, value in expected.items():
        assert accumulator.Scalars(tag)[0].value == pytest.approx(value)


def test_default_training_endpoint_is_policy_steps_not_parallel_transitions() -> None:
    """The selected 3,250-update endpoint stops at 390,000 policy steps."""
    config = load_config(Path(__file__).resolve().parents[1] / "config/training.yaml")["training"]
    record = row(
        config["iterations"], num_envs=config["num_envs"]["gpu"], num_steps=config["num_steps"]
    )
    assert record["environment_steps"] == 390_000
    assert record["transitions"] == 798_720_000
    assert record["transitions"] == record["environment_steps"] * config["num_envs"]["gpu"]


def test_navigation_real_events_parallel_count_changes_throughput_not_axis(tmp_path: Path) -> None:
    """Identical rollout horizons plot together while aggregate samples/s stay aggregate."""
    accumulator_module = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    events = []
    for num_envs in (2048, 16384):
        directory = tmp_path / str(num_envs)
        record = row(17, num_envs=num_envs)
        record["samples_per_second"] = record["transitions"] / 10
        record["end_to_end_samples_per_second"] = record["transitions"] / 12
        with TrainingLogger(directory, reward_profile="navigation") as logger:
            logger.log_update(record, np.zeros(5))
        events.append(accumulator_module.EventAccumulator(str(directory)).Reload())
    for event in events:
        assert {event.Scalars(tag)[0].step for tag in event.Tags()["scalars"]} == {17 * 120}
        assert event.Scalars("Navigation/success_rate")[0].value == 75
    for tag in ("Performance/update_fps", "Performance/end_to_end_fps"):
        seconds = 10 if tag.endswith("update_fps") else 12
        assert events[0].Scalars(tag)[0].value == pytest.approx(17 * 120 * 2048 / seconds)
        assert events[1].Scalars(tag)[0].value == pytest.approx(8 * events[0].Scalars(tag)[0].value)


def test_navigation_restart_purges_environment_steps_without_duplicate_scalars(
    tmp_path: Path,
) -> None:
    """A resumed event stream removes the old suffix using the same policy-step unit."""
    accumulator_module = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    with TrainingLogger(tmp_path, reward_profile="navigation", interval_seconds=0) as logger:
        for iteration in (1, 2, 3):
            logger.log_update(row(iteration), np.zeros(5))
    assert json.loads((tmp_path / "axis.json").read_text()) == {"step_unit": "environment_steps"}
    with TrainingLogger(
        tmp_path, reward_profile="navigation", interval_seconds=0, purge_step=240
    ) as logger:
        for iteration, success_rate in ((2, 0.5), (3, 0.6)):
            logger.log_update(row(iteration) | {"success_rate": success_rate}, np.zeros(5))
    accumulator = accumulator_module.EventAccumulator(str(tmp_path)).Reload()
    scalars = accumulator.Scalars("Navigation/success_rate")
    assert [scalar.step for scalar in scalars] == [120, 240, 360]
    assert [scalar.value for scalar in scalars] == [75, 50, 60]


@pytest.mark.parametrize("old_unit", [None, "total_transitions"])
def test_navigation_rejects_old_axis_before_creating_writer_or_mutating_events(
    tmp_path: Path, old_unit: str | None
) -> None:
    """Existing curves cannot silently mix aggregate samples with policy-step scalars."""
    (tmp_path / "events.out.tfevents.old").write_bytes(b"old event contents")
    if old_unit is not None:
        (tmp_path / "axis.json").write_text(json.dumps({"step_unit": old_unit}) + "\n")
    before = {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in tmp_path.iterdir()
    }
    writers = []

    def writer_factory(**options: Any) -> Writer:
        """Detect even a writer opening that would append a new event file."""
        writer = Writer(**options)
        writers.append(writer)
        return writer

    with pytest.raises(ValueError, match="choose a new --output"):
        TrainingLogger(tmp_path, reward_profile="navigation", writer_factory=writer_factory)
    assert writers == []
    assert {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in tmp_path.iterdir()
    } == before


def test_disabled_navigation_logger_creates_no_axis_marker_or_directory(tmp_path: Path) -> None:
    """Turning events off performs no filesystem work for the new axis format either."""
    directory = tmp_path / "disabled"
    with TrainingLogger(
        directory, reward_profile="navigation", enabled=False, writer_factory=Writer
    ) as logger:
        logger.write_config({})
        logger.log_update(row(), np.zeros(5), final=True)
    assert not directory.exists()


@struct.dataclass
class PoolState:
    """Four batched observation streams and pre/post-reset map assignments."""

    obs: jax.Array
    critic_obs: jax.Array
    map_id: jax.Array
    time: jax.Array


class PoolEnv:
    """Finish one different world per step, changing its density at autoreset."""

    num_envs = 4
    cfg = SimpleNamespace(
        map_mode="fixed_pool",
        reward_profile="navigation",
        map_pool_distances=(1.5, 0.4),
        maps_per_level=2,
    )

    def __init__(self, *, overlapping_timeouts: bool = False) -> None:
        """Optionally reach the time limit on a successful or colliding step."""
        self.overlapping_timeouts = overlapping_timeouts

    @staticmethod
    def reset() -> PoolState:
        """Give two initial worlds to each level."""
        return PoolState(jnp.ones((4, 2)), jnp.ones((4, 3)), jnp.arange(4), jnp.array(0))

    def step(self, state: PoolState, _action: jax.Array) -> tuple[PoolState, Any]:
        """Emit success, collision, timeout, and other failure on separate worlds."""
        world = jnp.arange(4)
        done = world == state.time
        success = done & (world == 0)
        collision = done & (world == 1)
        truncated = done & ((world == 2) | (self.overlapping_timeouts & (world < 2)))
        components = jnp.broadcast_to(jnp.arange(1, 6) * (state.time + 1), (4, 5))
        next_state = PoolState(
            state.obs + 0.2,
            state.critic_obs + 0.1,
            jnp.where(done, (state.map_id + 2) % 4, state.map_id),
            state.time + 1,
        )
        return next_state, SimpleNamespace(
            reward=components.sum(axis=-1),
            reward_components=components,
            done=done,
            terminated=done & (world != 2),
            truncated=truncated,
            success=success,
            collision=collision,
            instability=done & (world == 3),
            episode_return=jnp.arange(4) + state.time * 10,
            episode_length=jnp.full(4, state.time + 1),
            terminal_critic_obs=next_state.critic_obs + 100,
        )


def training_config() -> dict[str, Any]:
    """Use a tiny CPU learner while preserving online reference PPO semantics."""
    return {
        "ppo_variant": "rsl_reference",
        "hidden_dims": [],
        "num_steps": 4,
        "num_minibatches": 2,
        "update_epochs": 1,
        "gamma": 0.99,
        "gae_lambda": 0.95,
    }


def test_rollout_uses_pre_reset_level_and_accounts_for_every_actual_sample() -> None:
    """Density changes at autoreset affect later occupancy, not the ended episode."""
    env, config = PoolEnv(), training_config()
    agent, actor, critic = make_agent(123, 2, 3, config)
    result = jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset())
    stats = np.asarray(result.level_stats)
    assert stats.shape == (4, 2, 5)
    # Columns: completions, successes, collisions, timeouts, actual transitions.
    np.testing.assert_array_equal(stats.sum(axis=0), [[2, 1, 1, 0, 4], [2, 0, 0, 1, 12]])
    assert stats[..., -1].sum() == 4 * env.num_envs
    np.testing.assert_array_equal(stats[:, :, -1], [[2, 2], [1, 3], [0, 4], [1, 3]])
    assert result.reward_components.shape == (4, 5)
    np.testing.assert_allclose(result.reward_components.mean(axis=0), np.arange(1, 6) * 2.5)
    assert result.transitions.rewards.shape == (4, 4)
    # The one timeout receives RSL value compensation; raw plotted terms do not.
    np.testing.assert_allclose(result.transitions.rewards[0], np.full(4, 15))
    np.testing.assert_allclose(
        result.transitions.rewards[2, 2], 45 + 0.99 * result.transitions.values[2, 2], rtol=1e-6
    )


def test_rollout_metric_reducer_keeps_level_stats_and_five_reward_terms() -> None:
    """The sampler exposes compact level/reward summaries independently of learning."""
    env, config = PoolEnv(), training_config()
    agent, actor, critic = make_agent(321, 2, 3, config)
    metrics = rollout_metrics(jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset()))
    np.testing.assert_array_equal(metrics["level_stats"], [[2, 1, 1, 0, 4], [2, 0, 0, 1, 12]])
    np.testing.assert_allclose(metrics["reward_components"], np.arange(1, 6) * 2.5)
    assert metrics["level_stats"].shape == (2, 5)


def test_level_timeouts_exclude_physical_endings_and_keep_bootstrap() -> None:
    """Time-limit flags can coincide with physical endings but count only pure timeouts."""
    env, config = PoolEnv(overlapping_timeouts=True), training_config()
    agent, actor, critic = make_agent(456, 2, 3, config)
    result = jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset())
    totals = np.asarray(result.level_stats).sum(axis=0)
    np.testing.assert_array_equal(totals[:, :4], [[2, 1, 1, 0], [2, 0, 0, 1]])
    assert totals[:, 3].sum() == result.episode_stats[:, 7].sum() == 1
    # Keep pinned RSL's reward augmentation for every original truncation flag,
    # including the two coincident physical endings. Only reporting changed.
    for time, world in [(0, 0), (1, 1), (2, 2)]:
        raw_reward = 15 * (time + 1)
        np.testing.assert_allclose(
            result.transitions.rewards[time, world],
            raw_reward + config["gamma"] * result.transitions.values[time, world],
            rtol=1e-6,
        )


@struct.dataclass
class DiagnosticState:
    """Keep previous issued commands independently of terminal endpoint gyro."""

    obs: jax.Array
    critic_obs: jax.Array
    steps: jax.Array
    last_action: jax.Array
    gyro: jax.Array


class DiagnosticEnv:
    """Known reset/timeout endpoints with independently assembled smooth costs."""

    num_envs = 2
    cfg = SimpleNamespace(reward_profile="navigation", reward_smooth=0.15, reward_action=0.05)

    def __init__(self, component_offset: float = 0.0) -> None:
        """Optionally inject a reward bookkeeping error, without altering dynamics."""
        self.component_offset = component_offset

    @staticmethod
    def reset() -> DiagnosticState:
        """Start with no thrust, as the physical environment's reset command does."""
        return DiagnosticState(
            jnp.ones((2, 2)), jnp.ones((2, 3)), jnp.zeros(2), jnp.zeros((2, 4)), jnp.zeros((2, 3))
        )

    def step(self, state: DiagnosticState, raw_action: jax.Array) -> tuple[DiagnosticState, Any]:
        """Every second step times out and zeroes the next state's control/rate history."""
        command = jnp.tanh(raw_action)
        command = command.at[:, 3].set((command[:, 3] + 1) / 2)
        delta = command - state.last_action
        slew = jnp.sqrt(jnp.sum(delta[:, :3] ** 2, axis=-1) + 4 * delta[:, 3] ** 2)
        magnitude = command[:, 0] ** 2 + command[:, 1] ** 2 + 4 * command[:, 2] ** 2
        smooth = -0.15 * slew - 0.05 * magnitude
        components = jnp.zeros((2, 5)).at[:, 0].set(1).at[:, 3].set(smooth)
        reward = components.sum(axis=-1)
        components = components.at[:, 3].add(self.component_offset)
        done = state.steps == 1
        gyro = jnp.array([[0.0, 0.0, 3.0], [0.0, 0.0, -5.0]])
        next_state = state.replace(
            obs=state.obs + 0.1,
            critic_obs=state.critic_obs + 0.2,
            steps=jnp.where(done, 0, state.steps + 1),
            last_action=jnp.where(done[:, None], 0, command),
            gyro=jnp.where(done[:, None], 0, gyro),
        )
        return next_state, SimpleNamespace(
            reward=reward,
            reward_components=components,
            done=done,
            terminated=jnp.zeros(2, bool),
            truncated=done,
            success=jnp.zeros(2, bool),
            collision=jnp.zeros(2, bool),
            episode_return=reward,
            episode_length=state.steps + 1,
            terminal_critic_obs=next_state.critic_obs,
            terminal_gyro=gyro,
        )


def test_compact_diagnostics_include_reset_delta_and_pre_reset_gyro_without_bootstrap() -> None:
    """Raw NumPy command arithmetic verifies all reductions and valid timeout semantics."""
    env, config = DiagnosticEnv(), training_config()
    agent, actor, critic = make_agent(246, 2, 3, config)
    result = jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset())
    diagnostic = dict(zip(ROLLOUT_DIAGNOSTIC_NAMES, np.asarray(result.diagnostics).T))
    commands = np.tanh(np.asarray(result.transitions.actions))
    commands[..., 3] = (commands[..., 3] + 1) / 2
    previous = np.zeros((2, 4))
    expected_slew, expected_magnitude = [], []
    for step, command in enumerate(commands):
        delta = (command - previous) * [1, 1, 1, 2]
        expected_slew.append(np.linalg.norm(delta, axis=-1).mean())
        expected_magnitude.append(
            (command[:, 0] ** 2 + command[:, 1] ** 2 + 4 * command[:, 2] ** 2).mean()
        )
        previous = command if step % 2 == 0 else np.zeros((2, 4))
    np.testing.assert_allclose(diagnostic["smooth_slew_l2"], expected_slew, atol=2e-7)
    np.testing.assert_allclose(diagnostic["smooth_magnitude"], expected_magnitude, atol=1e-6)
    np.testing.assert_allclose(
        diagnostic["smooth_delta_cost"], -0.15 * np.array(expected_slew), atol=2e-7
    )
    np.testing.assert_allclose(
        diagnostic["smooth_magnitude_cost"], -0.05 * np.array(expected_magnitude), atol=2e-7
    )
    np.testing.assert_allclose(diagnostic["smooth_identity_error"], 0, atol=2e-7)
    np.testing.assert_allclose(diagnostic["reward_identity_error"], 0, atol=2e-7)
    # Last transition is reset, but physical rates are taken before that reset.
    np.testing.assert_array_equal(result.state.gyro, 0)
    np.testing.assert_array_equal(diagnostic["yaw_rate_abs_rad_s"], 4)
    metrics = rollout_metrics(jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset()))
    assert float(metrics["yaw_rate_abs_rad_s"]) == 4
    assert float(metrics["yaw_rate_valid_fraction"]) == 1
    assert float(metrics["reward_identity_error"]) < 2e-7


def test_identity_checks_detect_per_step_mismatch_instead_of_cancelling_means() -> None:
    """An incorrect smooth component is visible even though PPO reward remains finite."""
    env, config = DiagnosticEnv(component_offset=0.25), training_config()
    agent, actor, critic = make_agent(248, 2, 3, config)
    metrics = rollout_metrics(jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset()))
    np.testing.assert_allclose(metrics["smooth_identity_error"], 0.25, atol=2e-7)
    np.testing.assert_allclose(metrics["reward_identity_error"], 0.25, atol=2e-7)


def test_physical_step_retains_endpoint_gyro_after_autoreset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real task reset plumbing must not replace endpoint rates with the next episode's zero."""
    from crazyflow.tof.config import EnvConfig
    from crazyflow.tof.env import ToFEnv

    env = ToFEnv(
        EnvConfig(
            num_maps=1,
            map_size=4,
            domain_randomization=False,
            observation_noise=False,
            hover_hold_seconds=1,
            reward_profile="navigation",
        ),
        num_envs=2,
        device="cpu",
    )
    endpoint_gyro = jnp.array([[[0.0, 0.0, 3.0]], [[0.0, 0.0, -5.0]]])

    def endpoint(state: Any, _action: jax.Array) -> tuple[Any, jax.Array]:
        """Inject known rates only; exercise the task's real endpoint and reset code."""
        sim = state.sim.replace(states=state.sim.states.replace(ang_vel=endpoint_gyro))
        return state.replace(sim=sim), jnp.zeros(2, bool)

    monkeypatch.setattr(env, "_physics", endpoint)
    state = env.reset(jax.random.PRNGKey(121))
    state = state.replace(steps=jnp.full(2, env.cfg.max_episode_steps - 1, jnp.int32))
    next_state, info = env.step(state, jnp.zeros((2, 4)))
    np.testing.assert_array_equal(info.done, True)
    np.testing.assert_array_equal(info.terminal_gyro, endpoint_gyro[:, 0])
    np.testing.assert_array_equal(next_state.sim.states.ang_vel, 0)
    from crazyflow.tof.scene import nearest_obstacle

    expected_distance, _ = nearest_obstacle(env.scene, info.terminal_pos, state.map_id)
    np.testing.assert_allclose(info.terminal_obstacle_distance, expected_distance, atol=1e-6)


@struct.dataclass
class SpeedDiagnosticState:
    """Expose only the state needed to compare pre-reset speed and goal progress."""

    obs: jax.Array
    critic_obs: jax.Array
    pos: jax.Array
    goal: jax.Array
    desired_speed_init: jax.Array

    @property
    def sim(self) -> Any:
        """Use the same position view as the physical simulator state."""
        return SimpleNamespace(states=SimpleNamespace(pos=self.pos[:, None]))


class SpeedDiagnosticEnv:
    """Three known endpoints; returned next-state poses simulate unrelated autoresets."""

    num_envs = 3
    cfg = SimpleNamespace(
        reward_profile="navigation",
        reward_tracking=0.75,
        desired_speed_min=0.5,
        reward_clearance_distance=0.5,
        dt=1 / 15,
    )

    def __init__(self, velocities: jax.Array | None = None) -> None:
        """Allow threshold-boundary and invalid-physics samples to be tested independently."""
        self.velocities = (
            jnp.array([[1.3, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.0]])
            if velocities is None
            else velocities
        )

    @staticmethod
    def reset() -> SpeedDiagnosticState:
        """Mix far and near-goal distances with two different reset target speeds."""
        return SpeedDiagnosticState(
            jnp.ones((3, 2)),
            jnp.ones((3, 3)),
            jnp.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            jnp.array([[7.0, 0.0, 1.0], [0.7, 0.0, 1.0], [0.1, 0.0, 1.0]]),
            jnp.array([1.0, 1.0, 0.5]),
        )

    def step(self, state: SpeedDiagnosticState, _action: jax.Array) -> tuple[Any, Any]:
        """Use signed primitive clearance, not goal distance, for near-obstacle metrics."""
        done = jnp.ones(3, bool)
        next_state = state.replace(pos=jnp.full((3, 3), 100.0))
        return next_state, SimpleNamespace(
            reward=jnp.zeros(3),
            reward_components=jnp.zeros((3, 5)),
            done=done,
            terminated=done,
            truncated=jnp.zeros(3, bool),
            success=done,
            collision=jnp.zeros(3, bool),
            episode_return=jnp.zeros(3),
            episode_length=jnp.ones(3),
            terminal_critic_obs=state.critic_obs,
            terminal_pos=jnp.array([[0.1, 0.0, 1.0], [0.2, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            terminal_vel=self.velocities,
            terminal_obstacle_distance=jnp.array([0.3, 0.6, 0.5]),
        )


def speed_metrics(env: SpeedDiagnosticEnv) -> dict[str, Any]:
    """Collect physical diagnostics without requiring any policy optimizer update."""
    config = training_config() | {"num_steps": 1, "num_minibatches": 1}
    agent, actor, critic = make_agent(249, 2, 3, config)
    metrics = rollout_metrics(jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset()))
    return metrics


def test_speed_esdf_metrics_use_pre_reset_physics_and_preserve_target_semantics() -> None:
    """Known scalar arithmetic checks meters/seconds, signed relative error and both thresholds."""
    metrics = speed_metrics(SpeedDiagnosticEnv())
    expected = {
        "speed_actual_m_s": (1.3 + 0.8) / 3,
        "speed_target_m_s": (1 + 0.5 + 0.05) / 3,
        "speed_overspeed_fraction": 2 / 3,
        "speed_relative_error": (0.3 + 0.3 - 0.1) / 3,
        "clearance_near_fraction": 1 / 3,
        "clearance_nearest_surface_m": (0.3 + 0.6 + 0.5) / 3,
        "progress_capped_fraction": 2 / 3,
        "navigation_diagnostics_valid_fraction": 1,
    }
    for key, value in expected.items():
        np.testing.assert_allclose(metrics[key], value, atol=2e-7)


def test_overspeed_diagnostic_tolerance_is_strict_and_not_the_reward_threshold() -> None:
    """Exactly +0.1m/s is excluded; slightly above it counts, including near the goal."""
    env = SpeedDiagnosticEnv(jnp.array([[1.1, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.1501]]))
    metrics = speed_metrics(env)
    np.testing.assert_allclose(metrics["speed_overspeed_fraction"], 1 / 3, atol=1e-7)
    assert float(metrics["speed_relative_error"]) > 0


def test_speed_diagnostics_mask_nonfinite_endpoints_without_stopping_a_rollout() -> None:
    """An invalid physical outcome remains excluded from finite-sample diagnostic averages."""
    env = SpeedDiagnosticEnv(jnp.array([[1.3, 0.0, 0.0], [jnp.nan, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    metrics = speed_metrics(env)
    np.testing.assert_allclose(metrics["navigation_diagnostics_valid_fraction"], 2 / 3, atol=1e-7)
    np.testing.assert_allclose(metrics["speed_actual_m_s"], 0.65, atol=1e-7)
    np.testing.assert_allclose(metrics["speed_relative_error"], 0.1, atol=1e-7)
    np.testing.assert_allclose(metrics["progress_capped_fraction"], 0.5, atol=1e-7)
    assert all(
        np.isfinite(float(metrics[key]))
        for key in (
            "speed_target_m_s",
            "speed_overspeed_fraction",
            "clearance_near_fraction",
            "clearance_nearest_surface_m",
            "progress_capped_fraction",
        )
    )


@struct.dataclass
class MixedPoolState:
    """Expose positions through the simulator interface without any simulated physics."""

    obs: jax.Array
    critic_obs: jax.Array
    map_id: jax.Array
    pos: jax.Array
    time: jax.Array

    @property
    def sim(self) -> Any:
        """Provide the same batched position view as a real Crazyflow state."""
        return SimpleNamespace(states=SimpleNamespace(pos=self.pos[:, None]))


class MixedPoolEnv:
    """Cross two opposite density boundaries at termination on one shared mixed map."""

    num_envs = 2
    cfg = SimpleNamespace(
        map_mode="fixed_pool",
        map_layout="mixed",
        reward_profile="navigation",
        map_pool_distances=(1.5, 0.4),
        maps_per_level=2,
    )
    scene = Scene(
        centers=jnp.zeros((1, 1, 3)),
        half_sizes=jnp.ones((1, 1, 3)),
        kinds=jnp.zeros((1, 1), jnp.int32),
        rotations=jnp.tile(jnp.eye(3), (1, 1, 1, 1)),
        free_points=jnp.zeros((1, 1, 3)),
        counts=np.zeros((1, 2), int),
        density_grid=jnp.array([[[1.5, 1.5], [0.4, 0.4]]]),
        map_size=2.0,
    )

    @staticmethod
    def reset() -> MixedPoolState:
        """Assign both worlds to map zero, but put them in different spatial cells."""
        return MixedPoolState(
            jnp.ones((2, 2)),
            jnp.ones((2, 3)),
            jnp.zeros(2, jnp.int32),
            jnp.array([[-0.5, 0.0, 1.0], [0.5, 0.0, 1.0]]),
            jnp.array(0),
        )

    @staticmethod
    def step(state: MixedPoolState, _action: jax.Array) -> tuple[MixedPoolState, Any]:
        """Finish in opposite cells, then autoreset both worlds into the sparse cell."""
        done = jnp.full(2, state.time == 0)
        next_state = state.replace(
            obs=state.obs + 0.1,
            critic_obs=state.critic_obs + 0.2,
            pos=jnp.array([[-0.5, 0.0, 1.0], [-0.5, 0.0, 1.0]]),
            time=state.time + 1,
        )
        return next_state, SimpleNamespace(
            reward=jnp.zeros(2),
            done=done,
            terminated=done,
            truncated=jnp.zeros(2, bool),
            success=done & jnp.array([True, False]),
            collision=done & jnp.array([False, True]),
            episode_return=jnp.zeros(2),
            episode_length=jnp.ones(2),
            terminal_critic_obs=next_state.critic_obs,
            terminal_pos=jnp.array([[0.5, 0.0, 1.0], [-0.5, 0.0, 1.0]]),
        )


def test_mixed_map_levels_use_spatial_samples_and_terminal_outcome_regions() -> None:
    """Shared map IDs cannot replace cell lookup; autoreset must not reassign outcomes."""
    env = MixedPoolEnv()
    config = training_config() | {"num_steps": 2, "num_minibatches": 1}
    agent, actor, critic = make_agent(789, 2, 3, config)
    result = jax.jit(make_rollout(env, actor, critic, config))(agent, env.reset())
    stats = np.asarray(result.level_stats)
    # Step zero starts one world per density, but success ends in the dense
    # region and collision ends in the sparse region before both autoreset.
    np.testing.assert_array_equal(stats[0], [[1, 0, 1, 0, 1], [1, 1, 0, 0, 1]])
    # Both next samples are sparse, despite the preceding dense success.
    np.testing.assert_array_equal(stats[1], [[0, 0, 0, 0, 2], [0, 0, 0, 0, 0]])
    np.testing.assert_array_equal(stats.sum(axis=0), [[1, 0, 1, 0, 3], [1, 1, 0, 0, 1]])
    assert stats[..., -1].sum() == config["num_steps"] * env.num_envs
