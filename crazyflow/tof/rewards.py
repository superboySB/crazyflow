"""Navigation rewards evaluated entirely inside the batched JAX rollout.

The navigation objective has five weighted components. Positive distance progress
is capped by desired speed; a one-sided speed cost permits cautious slowing and
grows quadratically above the target. ESDF proximity and command regularization support
obstacle avoidance without curriculum. All calculations stay on the rollout device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    from crazyflow.tof.config import EnvConfig

NAVIGATION_REWARD_NAMES = ("progress", "tracking", "clearance", "smooth", "terminal")
LEGACY_REWARD_NAMES = (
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


def reward_names(profile: str) -> tuple[str, ...]:
    """Return labels in exactly the order of the device-side reward vector."""
    if profile == "navigation":
        return NAVIGATION_REWARD_NAMES
    if profile == "legacy":
        return LEGACY_REWARD_NAMES
    raise ValueError(f"Unknown reward profile: {profile}")


def huber(value: jax.Array, delta: float) -> jax.Array:
    """Quadratic-to-linear penalty with unit slope outside the central region."""
    value = jnp.abs(value)
    return jnp.where(value <= delta, 0.5 * value**2 / delta, value - 0.5 * delta)


def navigation_smooth_terms(
    cfg: EnvConfig, action: jax.Array, previous_action: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return raw slew/magnitude and their two weighted per-decision costs.

    Commands are requested roll, pitch, yaw and collective after squash. Map
    collective to [-1, 1] only for the L2 delta, so all four channels share a
    range. Sustaining collective has no magnitude cost. These are command costs,
    not body angular velocity costs, and contain no timestep multiplier.
    """
    slew = jnp.linalg.norm((action - previous_action) * jnp.array([1.0, 1.0, 1.0, 2.0]), axis=-1)
    magnitude = action[..., 0] ** 2 + action[..., 1] ** 2 + 4 * action[..., 2] ** 2
    return slew, magnitude, -cfg.reward_smooth * slew, -cfg.reward_action * magnitude


def navigation_speed_terms(
    cfg: EnvConfig, distance: jax.Array, speed: jax.Array, desired_speed_init: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return target speed, diagnostic relative error and one-sided speed cost.

    Keep the observation target and relative-error diagnostic unchanged. Charge
    only physical overspeed in m/s: a nonzero initial slope discourages small
    excess, with a quadratic tail and no capped-cost shortcut at high speed.
    Slowing or waiting has no speed cost; progress and terminal rewards guide
    navigation, while ESDF still penalizes remaining close to obstacles.
    """
    desired = desired_speed_init * jnp.clip(distance, 0, 1)
    scale = jnp.maximum(desired_speed_init, cfg.desired_speed_min)
    error = (speed - desired) / scale
    excess = jnp.maximum(speed - desired, 0)
    loss = excess * (1 + excess)
    return desired, error, -cfg.reward_tracking * loss


def navigation_esdf_terms(
    cfg: EnvConfig, obstacle_distance: jax.Array, speed: jax.Array, desired_speed_init: jax.Array
) -> jax.Array:
    """CrazyRL ESDF-shaped proximity cost with a simple overspeed risk factor.

    Distance is the reference point to the nearest analytic surface, including
    room boundaries. Signed penetrations saturate at zero surface clearance;
    they cannot amplify the exponent. The slope 5/m is the reference task's scale.
    Above the reset speed, increase risk linearly so crossing a dangerous region
    faster does not simply reduce the number of proximity penalties paid.
    """
    intrusion = jnp.clip(
        cfg.reward_clearance_distance - obstacle_distance, 0, cfg.reward_clearance_distance
    )
    risk = jnp.maximum(1, speed / jnp.maximum(desired_speed_init, cfg.desired_speed_min))
    return -cfg.reward_clearance * jnp.expm1(5 * intrusion) * risk


def navigation_reward_terms(
    cfg: EnvConfig,
    pos: jax.Array,
    previous_pos: jax.Array,
    quat: jax.Array,
    vel_b: jax.Array,
    action: jax.Array,
    previous_action: jax.Array,
    goal: jax.Array,
    desired_speed_init: jax.Array,
    obstacle_distance: jax.Array,
    collision: jax.Array,
    success: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return total reward, its five weighted terms, and observed target speed.

    Only positive progress is capped: arbitrarily fast retreat cannot create a
    profitable distance loop. Speed, ESDF and command costs are per decision;
    heading retains its bounded timestep-scaled contribution. This constrains
    reward incentives, not the physical velocity or observation signal. A
    collision always takes priority over simultaneous success.
    """
    relative = goal - pos
    distance = jnp.linalg.norm(relative, axis=-1)
    previous_distance = jnp.linalg.norm(goal - previous_pos, axis=-1)
    rotation = Rotation.from_quat(quat)
    speed = jnp.linalg.norm(vel_b, axis=-1)
    desired_speed, _, speed_cost = navigation_speed_terms(cfg, distance, speed, desired_speed_init)
    horizontal_distance = jnp.linalg.norm(relative[:, :2], axis=-1)
    forward = rotation.as_matrix()[:, :2, 0]
    forward_norm = jnp.linalg.norm(forward, axis=-1)
    heading_cos = jnp.sum(forward * relative[:, :2], axis=-1) / jnp.maximum(
        forward_norm * horizontal_distance, 1e-6
    )
    heading_error = (1 - jnp.clip(heading_cos, -1, 1)) * jnp.clip(horizontal_distance, 0, 1)
    _, _, slew_cost, magnitude_cost = navigation_smooth_terms(cfg, action, previous_action)
    terminal = success.astype(jnp.float32) * (~collision) - collision.astype(jnp.float32)
    components = jnp.stack(
        [
            cfg.reward_progress * jnp.minimum(previous_distance - distance, desired_speed * cfg.dt),
            speed_cost - cfg.reward_heading * cfg.dt * heading_error,
            navigation_esdf_terms(cfg, obstacle_distance, speed, desired_speed_init),
            slew_cost + magnitude_cost,
            cfg.reward_terminal * terminal,
        ],
        -1,
    )
    return jnp.sum(components, -1), components, desired_speed


def legacy_reward_terms(
    cfg: EnvConfig,
    pos: jax.Array,
    previous_pos: jax.Array,
    quat: jax.Array,
    vel_b: jax.Array,
    action: jax.Array,
    previous_action: jax.Array,
    goal: jax.Array,
    desired_speed_init: jax.Array,
    obstacle_distance: jax.Array,
    collision: jax.Array,
    success: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The unchanged reference static-goal objective for historical models."""
    relative = goal - pos
    distance = jnp.linalg.norm(relative, axis=-1)
    delta = jnp.linalg.norm(goal - previous_pos, axis=-1) - distance
    forward = Rotation.from_quat(quat).as_matrix()[:, :2, 0]
    forward /= jnp.linalg.norm(forward, axis=-1, keepdims=True) + 1e-6
    goal_dir = relative[:, :2] / (jnp.linalg.norm(relative[:, :2], axis=-1, keepdims=True) + 1e-6)
    slowdown = jnp.clip(distance, 0, 1)
    yaw = (jnp.sum(forward * goal_dir, -1) - 1) * slowdown
    yaw = jnp.where(distance < 0.2, 0, yaw)
    speed = jnp.linalg.norm(vel_b, axis=-1)
    desired_speed = desired_speed_init * slowdown
    misalignment = speed * (1 - jnp.clip(vel_b[:, 0] / jnp.maximum(speed, 1e-6), -1, 1))
    excess = -jnp.minimum(jnp.expm1(jnp.clip((speed - desired_speed) * 5, 0, 20)), 5)
    clearance = -jnp.expm1(5 * jnp.maximum(0.5 - obstacle_distance, 0))
    components = jnp.stack(
        [
            jnp.minimum(delta, 0.01),
            yaw,
            -jnp.linalg.norm(action, axis=-1),
            -jnp.linalg.norm(action - previous_action, axis=-1),
            -huber(misalignment, 0.2),
            excess,
            2 * jnp.exp(-5 * jnp.abs(speed - desired_speed)),
            -huber(pos[:, 2] - goal[:, 2], 0.3),
            -collision.astype(jnp.float32),
            clearance,
            success.astype(jnp.float32),
        ],
        -1,
    )
    weights = jnp.array(
        [
            cfg.reward_distance,
            cfg.reward_yaw,
            cfg.reward_action,
            cfg.reward_action_change,
            cfg.reward_velocity_direction,
            cfg.reward_speed_excess,
            cfg.reward_speed_match,
            cfg.reward_height,
            cfg.reward_collision,
            cfg.reward_esdf,
            cfg.reward_success,
        ],
        jnp.float32,
    )
    return jnp.sum(components * weights, -1), components * weights, desired_speed


def reward_terms(cfg: EnvConfig, *arguments: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Select a static objective while tracing, with no device/host transfer."""
    implementation = (
        navigation_reward_terms if cfg.reward_profile == "navigation" else legacy_reward_terms
    )
    return implementation(cfg, *arguments)
