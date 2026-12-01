"""TensorBoard units, event readability and shutdown without drone simulation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from crazyflow.tof.logging import CUSTOM_SCALARS, METRIC_SEMANTICS, REWARD_NAMES, TrainingLogger

if TYPE_CHECKING:
    from pathlib import Path


def record(iteration: int = 1) -> dict[str, Any]:
    """Represent one already transferred host summary, including task curriculum."""
    return {
        "iteration": iteration,
        "transitions": iteration * 249600,
        "seconds": 12.4,
        "update_seconds": 0.5,
        "collection_and_learning_seconds": 0.45,
        "samples_per_second": 499200.0,
        "end_to_end_samples_per_second": 40258.0,
        "episodes": 8,
        "success_rate": 0.75,
        "curriculum_success_rate": 0.92,
        "collision_rate": 0.125,
        "instability_rate": 0.0,
        "died_rate": 0.125,
        "timeout_rate": 0.125,
        "episode_return": 16.0,
        "episode_length": 240.0,
        "step_reward": 1.0,
        "policy_loss": -0.03,
        "value_loss": 2.4,
        "entropy": 1.5,
        "kl": 0.01,
        "lr": 0.0005,
        "action_std": 0.8,
        "minimum_action_std": 0.5,
        "obstacle_min_distance": 1.5,
        "hover_hold_seconds": 0.1,
        "reward_speed_excess": 0.5,
        "reward_speed_match": 0.0,
        "map_generation": 2,
    }


class FakeWriter:
    """Capture asynchronous-writer inputs without requiring the TensorBoard package."""

    def __init__(self, **options: Any) -> None:
        """Retain writer options and independent scalar/text/custom-panel streams."""
        self.options = options
        self.scalars: dict[tuple[str, int], Any] = {}
        self.texts: dict[str, str] = {}
        self.panels: dict[str, Any] = {}
        self.flushes = 0
        self.closes = 0

    def add_scalar(self, tag: str, value: Any, step: int) -> None:
        """Capture a scalar's value and axis without mutating the supplied row."""
        self.scalars[tag, step] = value

    def add_text(self, tag: str, value: str, _step: int) -> None:
        """Capture run configuration and metric-unit documentation."""
        self.texts[tag] = value

    def add_custom_scalars(self, panels: dict[str, Any]) -> None:
        """Retain the complete TensorBoard Custom Scalars layout."""
        self.panels = panels

    def flush(self) -> None:
        """Count explicit flushes, which should occur only when closing."""
        self.flushes += 1

    def close(self) -> None:
        """Count writer shutdowns."""
        self.closes += 1


def test_logger_uses_baseline_tags_percent_units_and_per_step_reward_contributions(
    tmp_path: Path,
) -> None:
    """Values retain physical meaning and the baseline's misleading Episode prefix."""
    logger = TrainingLogger(tmp_path, writer_factory=FakeWriter)
    writer = logger.writer
    with logger:
        logger.write_config({"algorithm": "PPO"})
        logger.log_update(record(), np.arange(11) / 10)
        assert writer.scalars["Metrics/success_rate", 1] == 92
        assert writer.scalars["Metrics/rollout_success_rate", 1] == 75
        assert writer.scalars["Metrics/Died/collision", 1] == 12.5
        assert writer.scalars["Episode/vel_direction_penalty", 1] == 0.4
        assert writer.scalars["Train/mean_reward", 1] == 16
        assert writer.scalars["Train/mean_reward/time", 12] == 16
        assert writer.scalars["Metrics/hover_hold_requirement_s", 1] == 0.1
        assert writer.scalars["Curriculum/map_generation", 1] == 2
        assert writer.scalars["Perf/total_transitions", 1] == 249600
        assert writer.flushes == 0
        assert writer.panels == CUSTOM_SCALARS
        assert writer.texts["Run/metric_semantics"] == METRIC_SEMANTICS
    assert writer.flushes == writer.closes == 1
    assert writer.options["max_queue"] == 128
    assert writer.options["flush_secs"] == 10
    logger.close()
    assert writer.closes == 1


def test_logging_interval_keeps_first_final_and_counts_skipped_episodes(tmp_path: Path) -> None:
    """Subsampling event writes does not drop the first/final checkpoint's metrics."""
    logger = TrainingLogger(tmp_path, interval=3, interval_seconds=0, writer_factory=FakeWriter)
    writer = logger.writer
    with logger:
        for index in range(1, 6):
            logger.log_update(record(index), np.zeros(11), final=index == 5)
    steps = {step for tag, step in writer.scalars if tag == "Metrics/success_rate"}
    assert steps == {1, 3, 5}
    assert writer.scalars["Train/completed_episodes", 5] == 40


def test_default_time_interval_preserves_first_final_and_skipped_episode_counts(
    tmp_path: Path,
) -> None:
    """Sample elapsed training time, independently of the number of PPO updates."""
    logger = TrainingLogger(tmp_path, writer_factory=FakeWriter)
    writer = logger.writer
    with logger:
        for index, seconds in enumerate((100.0, 109.9, 110.0, 119.9, 120.0, 120.1), 1):
            row = {**record(index), "seconds": seconds}
            logger.log_update(row, np.zeros(11), final=index == 6)
    steps = {step for tag, step in writer.scalars if tag == "Metrics/success_rate"}
    assert steps == {1, 3, 5, 6}
    assert writer.scalars["Train/completed_episodes", 6] == 48


@pytest.mark.parametrize("seconds", [-1, float("nan"), float("inf")])
def test_invalid_time_interval_is_rejected(tmp_path: Path, seconds: float) -> None:
    """Reject settings that would silently disable useful scalar records."""
    with pytest.raises(ValueError, match="interval_seconds"):
        TrainingLogger(tmp_path, interval_seconds=seconds, writer_factory=FakeWriter)


def test_disabled_logger_needs_no_tensorboard_and_creates_no_files(tmp_path: Path) -> None:
    """A disabled writer skips all backend initialization and filesystem writes."""
    with TrainingLogger(tmp_path, enabled=False) as logger:
        logger.write_config({})
        logger.log_update(record(), np.zeros(11))
        assert logger.writer is None
    assert list(tmp_path.iterdir()) == []


def test_writer_drains_events_after_training_exception(tmp_path: Path) -> None:
    """An exception in the PPO loop still flushes and closes the event queue."""
    logger = TrainingLogger(tmp_path, writer_factory=FakeWriter)
    writer = logger.writer
    with pytest.raises(RuntimeError, match="training interrupted"):
        with logger:
            logger.log_update(record(), np.zeros(11))
            raise RuntimeError("training interrupted")
    assert writer.flushes == writer.closes == 1


def test_real_tensorboard_event_has_baseline_scalars_text_and_custom_panels(tmp_path: Path) -> None:
    """Read a real event file with TensorBoard's reader instead of trusting mocks."""
    accumulator_module = pytest.importorskip(
        "tensorboard.backend.event_processing.event_accumulator"
    )
    with TrainingLogger(tmp_path) as logger:
        logger.write_config({"algorithm": "PPO", "num_envs": 2080})
        logger.log_update(record(), np.arange(11) / 10)
    assert list(tmp_path.glob("events.out.tfevents.*"))
    accumulator = accumulator_module.EventAccumulator(str(tmp_path)).Reload()
    tags = accumulator.Tags()
    assert "Metrics/success_rate" in tags["scalars"]
    assert "Metrics/obstacle_min_distance" in tags["scalars"]
    assert "Metrics/hover_hold_requirement_s" in tags["scalars"]
    assert "Loss/value_function" in tags["scalars"]
    assert "Perf/total_fps" in tags["scalars"]
    assert all(f"Episode/{name}" in tags["scalars"] for name in REWARD_NAMES)
    assert accumulator.Scalars("Metrics/success_rate")[0].value == 92
    assert accumulator.Scalars("Train/mean_reward")[0].step == 1
    assert "Run/metric_semantics/text_summary" in tags["tensors"]
    assert "custom_scalars__config__" in tags["tensors"]
