"""Queued TensorBoard task and asynchronous APPO diagnostics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from crazyflow.tof.rewards import reward_names

REWARD_NAMES = (
    "distance_reward",
    "yaw_direction_penalty",
    "action_magnitude_penalty",
    "action_change_penalty",
    "vel_direction_penalty",
    "vel_speed_excess_penalty",
    "vel_speed_match_reward",
    "z_position_penalty",
    "obstacle_collision_penalty",
    "esdf_reward",
    "succeed_reward",
)

METRIC_SEMANTICS = (
    "Metrics/success_rate is the environment's actual recent-100-completed-episode "
    "window used by the curriculum. Metrics/rollout_success_rate, other *_rate and "
    "Metrics/Died/* are percentages of completed episodes in the current PPO rollout. "
    "Train/mean_reward and Train/mean_episode_length average completed episodes in that "
    "rollout; initial randomized episode counters can increase reported lengths. "
    "Episode/* are weighted reward contributions averaged over rollout steps and "
    "environments, matching the frozen CrazyRL task's per-step log_dict and RSL's "
    "Episode/ prefix; despite that prefix these are not episode reward sums. "
    "Train/mean_step_reward is the sum of those raw environment contributions, before "
    "PPO timeout value compensation. Perf/collection_and_learning_time measures the "
    "single fused JAX update, including its first compilation; rollout and optimization "
    "are not separately synchronized for logging. Perf/total_fps includes map maintenance; "
    "Perf/end_to_end_fps additionally includes checkpoint, logging and previous host costs. "
    "Scalar steps are completed PPO updates; /time tags use elapsed run seconds. "
    "Training metrics are not held-out or Isaac sim2sim evaluation results."
)

NAVIGATION_STEP_UNIT = "environment_steps"

NAVIGATION_METRIC_SEMANTICS = (
    "Scalar Step is cumulative policy steps per environment, counted from collected "
    "trajectories, including "
    "discarded trajectories and excluding repeated learner optimization. It is not "
    "total environment transitions or physics substeps. "
    "Parallel environment count is excluded from the axis; throughput remains total "
    "samples per second. Navigation and Level outcome rates "
    "are percentages of completed episodes in this rollout. On mixed maps, Level/* "
    "outcomes use the terminal position's density region; sample_share uses each "
    "transition's starting region. Reward/* contains weighted mean per-step contributions "
    "before PPO timeout value compensation. Smooth/* shows the two direct per-command "
    "costs and their unweighted inputs: slew_l2 uses [roll,pitch,yaw,2*thrust-1] command "
    "differences and magnitude is roll^2+pitch^2+4*yaw^2, excluding collective. Their "
    "weighted delta_cost+magnitude_cost equals Reward/smooth. Checks/* are maximum "
    "absolute per-step identity errors over the rollout, before timeout compensation; "
    "the smooth check excludes the deliberate nonfinite-physics terminal fallback. "
    "Optimization/yaw_std is the updated raw Gaussian standard deviation. "
    "Optimization/yaw_saturation and Action/yaw_mean_saturation are fractions in [0,1] "
    "with abs(tanh(raw_yaw)) >= 0.99 for sampled and policy-mean commands on the same "
    "training observations. Mean commands are diagnostics, not separate deterministic "
    "evaluation rollouts. Action/yaw_sample_abs and yaw_mean_abs are normalized command "
    "magnitudes; yaw_raw_mean_abs is before tanh. Action/yaw_rate_abs_rad_s is the actual "
    "body-z angular velocity magnitude at each physics endpoint before autoreset, "
    "averaged over finite endpoint samples. Speed/actual_m_s and target_m_s use the "
    "pre-reset physical speed norm and distance-slowed desired speed. "
    "Speed/overspeed_fraction uses speed > target + 0.1 m/s, a diagnostic tolerance "
    "that does not change the reward. Speed/relative_error is signed "
    "(speed-target)/initial_desired_speed. The esdf_speed_v1 speed cost is "
    "-reward_tracking * where(relative_error > 0, relative_error, relative_error**2); "
    "it is combined with heading cost in Reward/tracking. "
    "Clearance/nearest_surface_m is the signed "
    "center-to-surface distance including room boundaries, before subtracting a drone "
    "radius. Clearance/near_fraction uses the configured ESDF warning distance. "
    "Progress/capped_fraction is the fraction with raw distance progress > target*dt. "
    "All three fractions are in [0,1], averaged over finite pre-reset endpoints. "
    "No curriculum or repeated map regeneration; "
    "training metrics are not held-out evaluation. Fixed-size GPU reductions reuse the "
    "single host transfer per APPO update; collection/learner wall times include "
    "same-GPU contention and overlap, so their sum is not an exclusive kernel time. "
    "Asynchronous events normally write every ten "
    "seconds, retaining first and final records."
)

CUSTOM_SCALARS = {
    "Navigation": {
        "Success and collision (%)": [
            "Multiline",
            ["Metrics/success_rate", "Metrics/rollout_success_rate", "Metrics/Died/collision"],
        ],
        "Episode return": ["Multiline", ["Train/mean_reward"]],
    },
    "Curriculum": {
        "Spacing (m) and hover hold (s)": [
            "Multiline",
            ["Metrics/obstacle_min_distance", "Metrics/hover_hold_requirement_s"],
        ],
        "Map generation": ["Multiline", ["Curriculum/map_generation"]],
    },
    "Rewards": {
        "Weighted contribution per step": [
            "Multiline",
            [f"Episode/{name}" for name in REWARD_NAMES],
        ]
    },
    "Optimization": {
        "PPO losses": ["Multiline", ["Loss/surrogate", "Loss/value_function", "Loss/entropy"]],
        "KL and learning rate": ["Multiline", ["Loss/kl", "Loss/learning_rate"]],
        "Throughput (samples per second)": ["Multiline", ["Perf/total_fps", "Perf/end_to_end_fps"]],
    },
}


class TrainingLogger:
    """Write small CPU summaries through TensorBoard's asynchronous event queue."""

    def __init__(
        self,
        directory: str | Path,
        *,
        enabled: bool = True,
        interval: int = 1,
        interval_seconds: float = 10.0,
        flush_seconds: float = 10.0,
        max_queue: int = 128,
        purge_step: int | None = None,
        writer_factory: Any = None,
        reward_profile: str = "legacy",
        map_distances: tuple[float, ...] = (),
    ) -> None:
        """Configure one writer; disabled logging imports no Torch/TensorBoard code."""
        if interval < 1 or flush_seconds <= 0 or max_queue < 1:
            raise ValueError("TensorBoard interval, flush_seconds and max_queue must be positive")
        if not np.isfinite(interval_seconds) or interval_seconds < 0:
            raise ValueError("TensorBoard interval_seconds must be finite and nonnegative")
        self.interval = interval
        self.reward_profile = reward_profile
        self.reward_names = reward_names(reward_profile)
        self.map_distances = tuple(map_distances)
        self.interval_seconds = interval_seconds
        self.last_log_seconds: float | None = None
        self.writer = None
        self.episodes = 0
        if enabled:
            if reward_profile == "navigation":
                directory = Path(directory)
                axis_file = directory / "axis.json"
                axis = {"step_unit": NAVIGATION_STEP_UNIT}
                has_events = any(directory.glob("events.out.tfevents.*"))
                if (axis_file.exists() and json.loads(axis_file.read_text()) != axis) or (
                    has_events and not axis_file.exists()
                ):
                    raise ValueError(
                        "TensorBoard directory uses an older or unknown Step unit; "
                        "choose a new --output directory to keep event axes separate."
                    )
                directory.mkdir(parents=True, exist_ok=True)
                axis_file.write_text(json.dumps(axis) + "\n")
            if writer_factory is None:
                try:
                    from torch.utils.tensorboard import SummaryWriter
                except ImportError as error:
                    raise RuntimeError(
                        "TensorBoard logging requires the training image's tensorboard package. "
                        "Rebuild the image or pass --no-tensorboard."
                    ) from error
                writer_factory = SummaryWriter
            self.writer = writer_factory(
                log_dir=str(directory),
                max_queue=max_queue,
                flush_secs=flush_seconds,
                purge_step=purge_step,
            )

    def __enter__(self) -> TrainingLogger:
        """Return the initialized writer context."""
        return self

    def __exit__(self, *_exception: Any) -> None:
        """Flush and close after normal completion or a training exception."""
        self.close()

    def close(self) -> None:
        """Drain queued events exactly once."""
        if self.writer is not None:
            writer, self.writer = self.writer, None
            try:
                writer.flush()
            finally:
                writer.close()

    def write_config(self, metadata: dict[str, Any]) -> None:
        """Record configuration and metric units once, outside the update loop."""
        if self.writer is not None:
            semantics = (
                NAVIGATION_METRIC_SEMANTICS
                if self.reward_profile == "navigation"
                else METRIC_SEMANTICS
            )
            self.writer.add_text("Run/metric_semantics", semantics, 0)
            self.writer.add_text(
                "Run/config", "```json\n" + json.dumps(metadata, indent=2) + "\n```", 0
            )
            panels = CUSTOM_SCALARS
            if self.reward_profile == "navigation":
                panels = {
                    "Navigation": {
                        "Episode outcomes (%)": [
                            "Multiline",
                            [
                                "Navigation/success_rate",
                                "Navigation/collision_rate",
                                "Navigation/timeout_rate",
                            ],
                        ],
                        "Success by terminal density (%)": [
                            "Multiline",
                            [f"Level/{spacing:g}m/success_rate" for spacing in self.map_distances],
                        ],
                        "Regional sample share (%)": [
                            "Multiline",
                            [f"Level/{spacing:g}m/sample_share" for spacing in self.map_distances],
                        ],
                    },
                    "Rewards": {
                        "Weighted mean per step": [
                            "Multiline",
                            [f"Reward/{name}" for name in self.reward_names],
                        ],
                        "Smooth cost decomposition": [
                            "Multiline",
                            ["Reward/smooth", "Smooth/delta_cost", "Smooth/magnitude_cost"],
                        ],
                    },
                    "Action": {
                        "Yaw saturation fraction": [
                            "Multiline",
                            ["Optimization/yaw_saturation", "Action/yaw_mean_saturation"],
                        ],
                        "Yaw command magnitude": [
                            "Multiline",
                            ["Action/yaw_sample_abs", "Action/yaw_mean_abs"],
                        ],
                    },
                    "Checks": {
                        "Maximum per-step identity errors": [
                            "Multiline",
                            ["Checks/smooth_identity_error", "Checks/reward_identity_error"],
                        ]
                    },
                    "Speed": {
                        "Actual and target (m/s)": [
                            "Multiline",
                            ["Speed/actual_m_s", "Speed/target_m_s"],
                        ],
                        "Constraint fractions": [
                            "Multiline",
                            [
                                "Speed/overspeed_fraction",
                                "Progress/capped_fraction",
                                "Clearance/near_fraction",
                            ],
                        ],
                    },
                    "Performance": {
                        "Samples per second": [
                            "Multiline",
                            ["Performance/update_fps", "Performance/end_to_end_fps"],
                        ]
                    },
                }
            if self.reward_profile == "navigation":
                panels = {
                    **panels,
                    "APPO": {
                        "Policy versions": [
                            "Multiline",
                            [
                                "APPO/behavior_version",
                                "APPO/target_version",
                                "APPO/learner_version",
                            ],
                        ],
                        "Lag and rejected batches": [
                            "Multiline",
                            ["APPO/policy_lag", "APPO/dropped_batches"],
                        ],
                        "Importance weights": [
                            "Multiline",
                            [
                                "APPO/importance_rho_mean",
                                "APPO/effective_sample_fraction",
                                "APPO/rho_clip_fraction",
                                "APPO/ppo_clip_fraction",
                            ],
                        ],
                        "Distribution KL": [
                            "Multiline",
                            [
                                "APPO/behavior_reference_kl",
                                "APPO/reference_kl",
                                "APPO/final_behavior_kl",
                            ],
                        ],
                        "Inclusive elapsed seconds": [
                            "Multiline",
                            [
                                "APPO/collection_seconds",
                                "APPO/learner_seconds",
                                "APPO/queue_age_seconds",
                                "APPO/sampler_queue_wait_seconds",
                            ],
                        ],
                    },
                }
            self.writer.add_custom_scalars(panels)

    def log_update(
        self, record: dict[str, Any], reward_components: np.ndarray, *, final: bool = False
    ) -> None:
        """Consume already transferred CPU metrics; never synchronize a JAX device."""
        self.episodes += int(record["episodes"])
        step = int(record["iteration"])
        elapsed_seconds = float(record["seconds"])
        first = self.last_log_seconds is None
        time_due = first or elapsed_seconds - self.last_log_seconds >= self.interval_seconds
        if self.writer is None or (
            not first and not final and (step % self.interval or not time_due)
        ):
            return
        self.last_log_seconds = elapsed_seconds
        if self.reward_profile == "navigation":
            self._log_navigation(record, reward_components)
            return
        scalars = {
            "Metrics/success_rate": 100
            * record.get("curriculum_success_rate", record["success_rate"]),
            "Metrics/rollout_success_rate": 100 * record["success_rate"],
            "Metrics/died_rate": 100 * record["died_rate"],
            "Metrics/time_out_rate": 100 * record["timeout_rate"],
            "Metrics/Died/collision": 100 * record["collision_rate"],
            "Metrics/Died/numerical_instability": 100 * record["instability_rate"],
            "Train/mean_reward": record["episode_return"],
            "Train/mean_episode_length": record["episode_length"],
            "Train/mean_step_reward": record["step_reward"],
            "Train/completed_episodes": self.episodes,
            "Loss/surrogate": record["policy_loss"],
            "Loss/value_function": record["value_loss"],
            "Loss/entropy": record["entropy"],
            "Loss/kl": record["kl"],
            "Loss/learning_rate": record["lr"],
            "Policy/mean_noise_std": record["action_std"],
            "Policy/min_noise_std": record["minimum_action_std"],
            "Perf/total_fps": record["samples_per_second"],
            "Perf/end_to_end_fps": record["end_to_end_samples_per_second"],
            "Perf/total_transitions": record["transitions"],
            "Perf/update_time": record["update_seconds"],
            "Perf/collection_and_learning_time": record["collection_and_learning_seconds"],
            "Perf/elapsed_seconds": record["seconds"],
        }
        optional = {
            "Metrics/obstacle_min_distance": "obstacle_min_distance",
            "Metrics/hover_hold_requirement_s": "hover_hold_seconds",
            "Curriculum/map_generation": "map_generation",
            "Curriculum/reward_speed_excess": "reward_speed_excess",
            "Curriculum/reward_speed_match": "reward_speed_match",
            "Curriculum/stage": "curriculum_stage",
        }
        scalars.update({tag: record[key] for tag, key in optional.items() if key in record})
        components = np.asarray(reward_components)
        if components.shape != (len(REWARD_NAMES),):
            raise ValueError("TensorBoard expects eleven weighted reward contributions")
        scalars.update(
            {f"Episode/{name}": float(value) for name, value in zip(REWARD_NAMES, components)}
        )
        for tag, value in scalars.items():
            self.writer.add_scalar(tag, value, step)
        elapsed = int(record["seconds"])
        self.writer.add_scalar("Train/mean_reward/time", record["episode_return"], elapsed)
        self.writer.add_scalar("Train/mean_episode_length/time", record["episode_length"], elapsed)

    def _log_navigation(self, record: dict[str, Any], components: np.ndarray) -> None:
        """One per-environment policy-step axis, without multiplying parallel worlds."""
        components = np.asarray(components)
        if components.shape != (len(self.reward_names),):
            raise ValueError("Reward metrics must match the selected reward profile")
        scalars = {
            "Navigation/success_rate": 100 * record["success_rate"],
            "Navigation/collision_rate": 100 * record["collision_rate"],
            "Navigation/timeout_rate": 100 * record["timeout_rate"],
            "Navigation/instability_rate": 100 * record["instability_rate"],
            "Navigation/mean_return": record["episode_return"],
            "Navigation/mean_episode_seconds": record["episode_length"] / 15,
            "Reward/total": float(components.sum()),
            "Optimization/policy_loss": record["policy_loss"],
            "Optimization/value_loss": record["value_loss"],
            "Optimization/kl": record["kl"],
            "Optimization/learning_rate": record["lr"],
            "Optimization/action_std": record["action_std"],
            "Performance/update_fps": record["samples_per_second"],
            "Performance/end_to_end_fps": record["end_to_end_samples_per_second"],
        }
        scalars.update(
            {f"Reward/{name}": float(value) for name, value in zip(self.reward_names, components)}
        )
        if "action_std_yaw" in record:
            scalars["Optimization/yaw_std"] = record["action_std_yaw"]
        if "yaw_saturation" in record:
            scalars["Optimization/yaw_saturation"] = record["yaw_saturation"]
        for tag, field in {
            "Action/yaw_mean_saturation": "yaw_mean_saturation",
            "Action/yaw_sample_abs": "yaw_sample_abs",
            "Action/yaw_mean_abs": "yaw_mean_abs",
            "Action/yaw_raw_mean_abs": "yaw_raw_mean_abs",
            "Action/yaw_rate_abs_rad_s": "yaw_rate_abs_rad_s",
            "Smooth/slew_l2": "smooth_slew_l2",
            "Smooth/magnitude": "smooth_magnitude",
            "Smooth/delta_cost": "smooth_delta_cost",
            "Smooth/magnitude_cost": "smooth_magnitude_cost",
            "Checks/smooth_identity_error": "smooth_identity_error",
            "Checks/reward_identity_error": "reward_identity_error",
            "Speed/actual_m_s": "speed_actual_m_s",
            "Speed/target_m_s": "speed_target_m_s",
            "Speed/overspeed_fraction": "speed_overspeed_fraction",
            "Speed/relative_error": "speed_relative_error",
            "Clearance/near_fraction": "clearance_near_fraction",
            "Clearance/nearest_surface_m": "clearance_nearest_surface_m",
            "Progress/capped_fraction": "progress_capped_fraction",
        }.items():
            if field in record:
                scalars[tag] = record[field]
        for index, spacing in enumerate(self.map_distances):
            prefix = f"Level/{spacing:g}m"
            if record.get(f"level_{index}_episodes", 0) > 0:
                scalars[f"{prefix}/success_rate"] = 100 * record[f"level_{index}_success_rate"]
            scalars[f"{prefix}/sample_share"] = 100 * record.get(f"level_{index}_sample_share", 0)
        scalars.update(
            {
                f"APPO/{name.removeprefix('appo_')}": value
                for name, value in record.items()
                if name.startswith("appo_")
            }
        )
        for tag, value in scalars.items():
            self.writer.add_scalar(tag, value, int(record["environment_steps"]))


def benchmark_host_logging(directory: str | Path, updates: int = 1000) -> dict[str, Any]:
    """Measure host event-writing costs only, with no simulator or PPO invocation."""
    if updates < 1:
        raise ValueError("updates must be positive")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    row = {
        "iteration": 1,
        "transitions": 249600,
        "seconds": 1.0,
        "update_seconds": 0.5,
        "collection_and_learning_seconds": 0.45,
        "samples_per_second": 499200.0,
        "end_to_end_samples_per_second": 450000.0,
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
    components = np.arange(11, dtype=np.float32) / 10
    timings = {}
    for enabled in (False, True):
        start = time.perf_counter()
        logger = TrainingLogger(
            directory / "tensorboard", enabled=enabled, interval_seconds=0, flush_seconds=30
        )
        startup = time.perf_counter() - start
        start = time.perf_counter()
        with logger:
            logger.write_config({"scope": "synthetic host summaries", "updates": updates})
            for step in range(1, updates + 1):
                logger.log_update(
                    {**row, "iteration": step, "transitions": step * 249600},
                    components,
                    final=step == updates,
                )
        timings["enabled" if enabled else "disabled"] = {
            "startup_ms": startup * 1000,
            "updates_and_final_flush_ms": (time.perf_counter() - start) * 1000,
        }
    extra = (
        timings["enabled"]["updates_and_final_flush_ms"]
        - timings["disabled"]["updates_and_final_flush_ms"]
    )
    result = {
        "scope": "Synthetic host-side SummaryWriter rows only; no environment, PPO or GPU work.",
        "qualification": "Not a measurement of total training slowdown or device synchronization.",
        "updates": updates,
        "interval": 1,
        "interval_seconds": 0,
        "max_queue": 128,
        "flush_seconds": 30,
        "timings": timings,
        "additional_ms_per_update": extra / updates,
        "final_flush_included": True,
    }
    (directory / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark CPU TensorBoard summaries without PPO")
    parser.add_argument("--benchmark-output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=1000)
    arguments = parser.parse_args()
    print(
        json.dumps(benchmark_host_logging(arguments.benchmark_output, arguments.updates), indent=2)
    )
