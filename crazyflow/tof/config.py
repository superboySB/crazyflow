"""CrazyRL task configuration and explicit Crazyflow plant selection.

Historical models select the native first-principles plant. New parity runs
can select the direct-wrench equivalent of the frozen CrazyRL Isaac task.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

NAVIGATION_REWARD_REVISION = "esdf_brake_v2"


@dataclass(frozen=True)
class EnvConfig:
    drone: str = "cf21B_500"
    # Missing fields in historical checkpoints intentionally select the original plant.
    dynamics_profile: str = "native"
    native_controller_profile: str = "reference"
    crazyrl_mass: float = 0.0522
    # Spin-averaged transverse inertia; yaw Schur complement releases 4 prop axes.
    # These are an explicit articulated-plant approximation, not controller J.
    crazyrl_inertia: tuple[float, float, float] = (
        2.385273839094902e-5,
        2.385273839094902e-5,
        4.640838035013539e-5,
    )
    crazyrl_com: tuple[float, float, float] = (0.0, 0.0, 0.0019310333735808038)
    crazyrl_angular_damping: float = 0.05
    geometry_variant: str = "legacy"
    collision_shape: str = "sphere"
    integrator: str = "rk4"
    model_params_path: str | None = None
    model_params: dict | None = None
    policy_hz: int = 15
    physics_hz: int = 150
    action_delay_steps: int = 4
    history_length: int = 10
    episode_seconds: float = 80.0
    camera_max_distance: float = 4.0
    camera_focal_length: float = 20.0
    camera_aperture: float = 20.955
    depth_invalid_rate_max: float = 0.15
    observation_noise: bool = True
    domain_randomization: bool = True
    mass_randomization_percent: float = 0.2
    wind_tau: float = 1.0
    wind_sigma: float = 0.5
    thrust_initial_min: float = 0.85
    thrust_initial_max: float = 1.0
    thrust_degradation_min: float = 0.10
    thrust_degradation_max: float = 0.15
    thrust_min_effectiveness: float = 0.7
    desired_speed_min: float = 0.5
    desired_speed_max: float = 1.5
    goal_noise: float = 0.15
    map_seed: int = 42
    num_maps: int = 2
    map_mode: str = "legacy"
    map_layout: str = "uniform"
    map_density_grid: int = 3
    map_pool_distances: tuple[float, ...] = (1.5, 1.15, 0.85, 0.6, 0.4)
    maps_per_level: int = 4
    enable_difficulty_curriculum: bool = True
    map_generation_reset_batches: int = 3000
    obstacle_min_distance_min: float = 0.4
    hover_hold_max_seconds: float = 2.0
    hover_hold_increment_seconds: float = 0.1
    map_size: float = 16.0
    obstacle_min_distance: float = 1.5
    obstacle_size_min: float = 0.4
    obstacle_size_max: float = 0.8
    floater_size_min: float = 0.4
    floater_size_max: float = 0.8
    spawn_clearance: float = 0.20
    drone_radius: float = 0.055
    hover_hold_seconds: float = 0.0
    hover_distance: float = 0.5
    hover_speed: float = 0.5
    reward_distance: float = 8.0
    reward_yaw: float = 0.3
    reward_action: float = 0.3
    reward_action_change: float = 0.5
    reward_velocity_direction: float = 0.15
    reward_speed_excess: float = 0.5
    reward_speed_match: float = 0.0
    reward_height: float = 0.25
    reward_collision: float = 80.0
    reward_esdf: float = 0.1
    reward_success: float = 80.0
    reward_profile: str = "legacy"
    reward_revision: str = NAVIGATION_REWARD_REVISION
    reward_progress: float = 4.0
    reward_tracking: float = 3.0
    reward_clearance: float = 0.1
    reward_smooth: float = 0.15
    reward_terminal: float = 80.0
    reward_clearance_distance: float = 0.5
    reward_heading: float = 0.0

    def __post_init__(self) -> None:
        """Reject task settings that would change timing or invalid distributions."""
        for name in ("crazyrl_inertia", "crazyrl_com", "map_pool_distances"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.dynamics_profile not in {"native", "crazyrl_wrench"}:
            raise ValueError("dynamics_profile must be native or crazyrl_wrench")
        if self.native_controller_profile not in {"reference", "native"}:
            raise ValueError("native_controller_profile must be reference or native")
        if self.map_mode not in {"legacy", "fixed_pool"}:
            raise ValueError("map_mode must be legacy or fixed_pool")
        if self.map_layout not in {"uniform", "mixed"}:
            raise ValueError("map_layout must be uniform or mixed")
        if self.map_layout == "mixed" and (
            self.map_mode != "fixed_pool"
            or self.map_density_grid < 2
            or self.map_density_grid**2 < len(self.map_pool_distances)
        ):
            raise ValueError(
                "Mixed maps require a fixed pool and enough density cells for every level"
            )
        if self.map_mode == "fixed_pool":
            import math

            if self.enable_difficulty_curriculum:
                raise ValueError("fixed_pool has no difficulty curriculum")
            if (
                self.maps_per_level < 1
                or not self.map_pool_distances
                or any(not math.isfinite(value) or value <= 0 for value in self.map_pool_distances)
            ):
                raise ValueError("Map pool requires positive distances and maps_per_level")
            if self.num_maps != len(self.map_pool_distances) * self.maps_per_level:
                raise ValueError("num_maps must equal levels times maps_per_level")
        if self.reward_profile not in {"legacy", "navigation"}:
            raise ValueError("reward_profile must be legacy or navigation")
        if self.reward_profile == "navigation":
            import math

            if self.reward_revision != NAVIGATION_REWARD_REVISION:
                raise ValueError("Unsupported navigation reward_revision")
            weights = (
                self.reward_progress,
                self.reward_tracking,
                self.reward_clearance,
                self.reward_smooth,
                self.reward_action,
                self.reward_terminal,
                self.reward_clearance_distance,
                self.reward_heading,
            )
            if (
                any(not math.isfinite(value) or value < 0 for value in weights)
                or self.reward_clearance_distance <= 0
            ):
                raise ValueError(
                    "Navigation reward weights must be nonnegative and clearance positive"
                )
            if not (
                math.isfinite(self.desired_speed_min)
                and math.isfinite(self.desired_speed_max)
                and 0 < self.desired_speed_min <= self.desired_speed_max
            ):
                raise ValueError("Navigation requires a positive finite desired speed range")
        if self.dynamics_profile == "crazyrl_wrench":
            import math

            if self.integrator != "symplectic_euler":
                raise ValueError("crazyrl_wrench requires integrator=symplectic_euler")
            if self.model_params_path is not None or self.model_params is not None:
                raise ValueError("Identified model_params require dynamics_profile=native")
            if not math.isfinite(self.crazyrl_mass) or self.crazyrl_mass <= 0:
                raise ValueError("crazyrl_mass must be finite and positive")
            if len(self.crazyrl_inertia) != 3 or any(
                not math.isfinite(value) or value <= 0 for value in self.crazyrl_inertia
            ):
                raise ValueError("crazyrl_inertia must contain three positive finite values")
            if len(self.crazyrl_com) != 3 or not all(map(math.isfinite, self.crazyrl_com)):
                raise ValueError("crazyrl_com must contain three finite values")
            if not math.isfinite(self.crazyrl_angular_damping) or self.crazyrl_angular_damping < 0:
                raise ValueError("crazyrl_angular_damping must be finite and nonnegative")
        if self.geometry_variant not in {"legacy", "crazyrl"}:
            raise ValueError("geometry_variant must be legacy or crazyrl")
        if self.collision_shape not in {"sphere", "body_support"}:
            raise ValueError("collision_shape must be sphere or body_support")
        if self.integrator not in {"euler", "rk4", "symplectic_euler"}:
            raise ValueError("integrator must be euler, rk4 or symplectic_euler")
        if self.physics_hz % self.policy_hz:
            raise ValueError("physics_hz must be divisible by policy_hz")
        if self.physics_hz != 150 or self.policy_hz != 15:
            raise ValueError("The CrazyRL parity task requires 150 Hz physics and 15 Hz policy")
        if self.history_length < 1 or self.num_maps < 1:
            raise ValueError("history_length and num_maps must be positive")
        if self.obstacle_min_distance <= 0 or self.map_generation_reset_batches < 1:
            raise ValueError("Map separation and regeneration interval must be positive")
        if not 0 <= self.mass_randomization_percent < 1:
            raise ValueError("mass_randomization_percent must be in [0, 1)")
        if not 0 <= self.depth_invalid_rate_max <= 1:
            raise ValueError("depth_invalid_rate_max must be in [0, 1]")

    @property
    def observation_size(self) -> int:
        return self.history_length * 28 + 64

    @property
    def critic_observation_size(self) -> int:
        return self.history_length * 37 + 64

    @property
    def max_episode_steps(self) -> int:
        return round(self.episode_seconds * self.policy_hz)

    @property
    def dt(self) -> float:
        return 1.0 / self.policy_hz

    def to_dict(self) -> dict[str, Any]:
        def portable(value: Any) -> Any:
            if isinstance(value, dict):
                return {key: portable(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return [portable(item) for item in value]
            return value

        return portable(asdict(self))


def env_config(values: dict[str, Any] | None = None) -> EnvConfig:
    """Validate a plain environment mapping, rejecting unknown settings."""
    values = values or {}
    valid = {field.name for field in fields(EnvConfig)}
    unknown = set(values) - valid
    if unknown:
        raise ValueError(f"Unknown environment settings: {sorted(unknown)}")
    return EnvConfig(**values)


def checkpoint_env_config(values: dict[str, Any]) -> EnvConfig:
    """Load historical inference metadata, removing retired yaw reward settings.

    This only migrates reward settings. Physics, observations, actions and the
    checkpoint's normalizer are untouched; old navigation returns must be scored
    again under the current objective. Training YAML remains strictly validated.
    """
    import warnings

    values = dict(values)
    retired = {"reward_yaw_effort", "reward_yaw_saturation", "yaw_saturation_threshold"}
    changed_navigation = (
        values.get("reward_profile") == "navigation"
        and values.get("reward_revision") != NAVIGATION_REWARD_REVISION
    )
    if changed_navigation or (
        values.get("reward_profile") == "navigation" and retired.intersection(values)
    ):
        warnings.warn(
            "Historical navigation rewards changed; evaluation returns are re-scored with "
            "the current default ESDF/speed weights. Policy inference is unchanged.",
            UserWarning,
            stacklevel=2,
        )
    if changed_navigation:
        # Old clearance=4 was a timestep-integrated quadratic coefficient, not
        # an ESDF coefficient. Never reinterpret it as 40 times the new weight.
        for name in (
            "reward_progress",
            "reward_tracking",
            "reward_clearance",
            "reward_smooth",
            "reward_terminal",
            "reward_clearance_distance",
        ):
            values.pop(name, None)
        values.update(
            reward_revision=NAVIGATION_REWARD_REVISION, reward_action=0.05, reward_heading=0.5
        )
    return env_config({name: value for name, value in values.items() if name not in retired})


def load_config(path: str | Path = "config/training.yaml") -> dict[str, Any]:
    """Load plain YAML sections; ``env_config(config['environment'])`` validates the task."""
    with Path(path).open() as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a mapping")
    env_config(config.get("environment", {}))
    return config
