"""Behavioral checks for the five-component navigation objective."""

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.tof.config import EnvConfig, checkpoint_env_config, env_config
from crazyflow.tof.rewards import (
    navigation_esdf_terms,
    navigation_reward_terms,
    navigation_smooth_terms,
    navigation_speed_terms,
    reward_names,
    reward_terms,
)


def arguments(**changes: Any) -> dict[str, Any]:
    values = {
        "cfg": EnvConfig(reward_profile="navigation"),
        "pos": jnp.array([[0.0, 0.0, 1.0]]),
        "previous_pos": jnp.array([[0.0, 0.0, 1.0]]),
        "quat": jnp.array([[0.0, 0.0, 0.0, 1.0]]),
        "vel_b": jnp.zeros((1, 3)),
        "action": jnp.array([[0.0, 0.0, 0.0, 0.5]]),
        "previous_action": jnp.array([[0.0, 0.0, 0.0, 0.5]]),
        "goal": jnp.array([[2.0, 0.0, 1.0]]),
        "desired_speed_init": jnp.ones(1),
        "obstacle_distance": jnp.ones(1),
        "collision": jnp.zeros(1, dtype=bool),
        "success": jnp.zeros(1, dtype=bool),
    }
    values.update(changes)
    return values


def test_progress_caps_only_forward_motion_and_keeps_full_retreat_cost():
    forward = arguments(previous_pos=jnp.array([[-0.2, 0.0, 1.0]]))
    backward = arguments(previous_pos=jnp.array([[0.2, 0.0, 1.0]]))
    weight = forward["cfg"].reward_progress
    for values, expected in [(forward, forward["cfg"].dt * weight), (backward, -0.2 * weight)]:
        total, components, _ = navigation_reward_terms(**values)
        np.testing.assert_allclose(components[:, 0], expected, atol=2e-6)
        np.testing.assert_allclose(total, components.sum(axis=-1))
        assert components.shape == (1, 5)


def test_scalar_tracking_permits_turns_and_penalizes_waiting():
    costs = []
    for velocity in [[1, 0, 0], [0, 0, 0], [0, 1, 0], [-1, 0, 0]]:
        _, terms, _ = navigation_reward_terms(**arguments(vel_b=jnp.array([velocity])))
        costs.append(float(terms[0, 1]))
    assert costs[0] == costs[2] == costs[3] == 0
    assert costs[1] == -0.75
    # Goal progress, rather than an extra lateral-speed penalty, ranks travel
    # direction. A necessary turn at the correct speed has no tracking cost.
    for pos, expected_sign in [([0.03, 0, 1], 1), ([-0.03, 0, 1], -1)]:
        _, terms, _ = navigation_reward_terms(**arguments(pos=jnp.array([pos])))
        assert float(terms[0, 0]) * expected_sign > 0


def test_tracking_uses_world_velocity_and_slows_down_at_goal():
    _, identity, speed = navigation_reward_terms(**arguments(vel_b=jnp.array([[1.0, 0, 0]])))
    _, rotated, _ = navigation_reward_terms(
        **arguments(
            quat=jnp.array([[0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5)]]),
            vel_b=jnp.array([[0.0, -1.0, 0.0]]),
        )
    )
    np.testing.assert_allclose(identity, rotated, atol=1e-6)
    np.testing.assert_allclose(speed, [1])
    at_goal = arguments(pos=jnp.array([[2.0, 0.0, 1.0]]))
    _, stopped, speed = navigation_reward_terms(**at_goal)
    _, moving, _ = navigation_reward_terms(**(at_goal | {"vel_b": jnp.array([[1.0, 0, 0]])}))
    assert stopped[0, 1] == 0 and moving[0, 1] < 0
    np.testing.assert_allclose(speed, [0])


def test_speed_loss_matches_the_selected_three_hour_model():
    cfg = EnvConfig(reward_profile="navigation")
    speeds = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0])
    desired, error, cost = navigation_speed_terms(cfg, jnp.ones(5) * 5, speeds, jnp.ones(5))
    np.testing.assert_allclose(desired, 1)
    np.testing.assert_allclose(error, [-1, -0.5, 0, 0.5, 1])
    np.testing.assert_allclose(cost, [-0.75, -0.1875, 0, -0.375, -0.75])
    # The observation target vanishes at the goal, but its normalizing scale
    # remains the positive initial command. No division by near-zero distance.
    _, error, cost = navigation_speed_terms(cfg, jnp.zeros(1), jnp.ones(1), jnp.ones(1))
    np.testing.assert_allclose(error, 1)
    np.testing.assert_allclose(cost, -0.75)


@pytest.mark.parametrize("initial", [0.5, 1.0, 1.5])
def test_speed_cost_normalizes_by_the_positive_reset_command(initial: float):
    cfg = EnvConfig(reward_profile="navigation")
    _, _, cost = navigation_speed_terms(
        cfg, jnp.full(4, 5.0), initial + jnp.array([-0.1, 0.0, 0.1, 0.2]), jnp.full(4, initial)
    )
    error = np.array([-0.1, 0, 0.1, 0.2]) / initial
    np.testing.assert_allclose(cost, -0.75 * np.where(error > 0, error, error**2), atol=1e-6)


@pytest.mark.parametrize("target", [0.5, 1.0, 1.5])
def test_sparse_straight_step_reward_is_maximal_at_commanded_speed(target: float):
    cfg = EnvConfig(reward_profile="navigation")
    values = []
    for ratio in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
        velocity = target * ratio
        total, _, _ = navigation_reward_terms(
            **arguments(
                cfg=cfg,
                pos=jnp.array([[velocity * cfg.dt, 0.0, 1.0]]),
                vel_b=jnp.array([[velocity, 0.0, 0.0]]),
                goal=jnp.array([[12.0, 0.0, 1.0]]),
                desired_speed_init=jnp.array([target]),
            )
        )
        values.append(float(total[0]))
    assert int(np.argmax(values)) == 2
    assert values[3] > values[4] > values[5]


def test_smoothness_does_not_penalize_constant_hover_thrust():
    for thrust in [0.0, 0.5, 1.0]:
        command = jnp.array([[0.0, 0.0, 0.0, thrust]])
        _, terms, _ = navigation_reward_terms(**arguments(action=command, previous_action=command))
        assert terms[0, 3] == 0
    _, changed, _ = navigation_reward_terms(
        **arguments(
            action=jnp.array([[1.0, 1.0, 1.0, 1.0]]),
            previous_action=jnp.array([[-1.0, -1.0, -1.0, 0.0]]),
        )
    )
    cfg = EnvConfig()
    np.testing.assert_allclose(changed[:, 3], [-4 * cfg.reward_smooth - 6 * cfg.reward_action])


def test_heading_cost_prefers_facing_goal_and_tolerates_temporary_turns():
    cfg = EnvConfig(reward_profile="navigation", reward_heading=0.5)
    costs = []
    for yaw in [0.0, np.pi / 2, np.pi]:
        quat = jnp.array([[0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)]])
        # Hold the same world velocity to isolate the heading cost.
        body_velocity = jnp.array([[np.cos(yaw), -np.sin(yaw), 0.0]])
        _, terms, _ = navigation_reward_terms(**arguments(cfg=cfg, quat=quat, vel_b=body_velocity))
        costs.append(float(terms[0, 1]))
    np.testing.assert_allclose(costs, [0.0, -0.5 * cfg.dt, -cfg.dt], atol=1e-6)
    # The local facing cost is bounded: a necessary 90 degree detour cannot
    # create a terminal-sized penalty in one step.
    assert abs(costs[1]) < cfg.reward_terminal / 100


def test_heading_cost_vanishes_at_horizontal_goal_and_scales_with_distance():
    cfg = EnvConfig(reward_profile="navigation", reward_heading=0.5)
    reverse = jnp.array([[0.0, 0.0, 1.0, 0.0]])
    _, far, _ = navigation_reward_terms(**arguments(cfg=cfg, quat=reverse))
    _, near, _ = navigation_reward_terms(
        **arguments(cfg=cfg, quat=reverse, goal=jnp.array([[0.1, 0.0, 1.0]]))
    )
    _, below, _ = navigation_reward_terms(
        **arguments(cfg=cfg, quat=reverse, goal=jnp.array([[0.0, 0.0, 2.0]]))
    )
    _, far_without, _ = navigation_reward_terms(**arguments(quat=reverse))
    _, near_without, _ = navigation_reward_terms(
        **arguments(quat=reverse, goal=jnp.array([[0.1, 0.0, 1.0]]))
    )
    _, below_without, _ = navigation_reward_terms(
        **arguments(quat=reverse, goal=jnp.array([[0.0, 0.0, 2.0]]))
    )
    np.testing.assert_allclose(far[:, 1] - far_without[:, 1], [-cfg.dt], atol=1e-6)
    np.testing.assert_allclose(near[:, 1] - near_without[:, 1], [-cfg.dt * 0.1], atol=1e-6)
    np.testing.assert_allclose(below[:, 1], below_without[:, 1], atol=1e-6)


def test_persistent_yaw_and_attitude_cost_magnitude_without_thrust_or_timestep():
    cfg = EnvConfig(reward_profile="navigation", reward_smooth=0.15, reward_action=0.05)
    costs = []
    for yaw in [0.0, 0.5, 1.0, -1.0]:
        command = jnp.array([[0.0, 0.0, yaw, 0.7]])
        _, terms, _ = navigation_reward_terms(
            **arguments(cfg=cfg, action=command, previous_action=command)
        )
        costs.append(float(terms[0, 3]))
    np.testing.assert_allclose(costs, [0.0, -0.05, -0.2, -0.2], atol=1e-6)
    # Same normalized roll/pitch commands receive one quarter of yaw's cost.
    for channel in (0, 1):
        command = jnp.array([[0.0, 0.0, 0.0, 1.0]]).at[0, channel].set(1.0)
        _, _, delta, magnitude = navigation_smooth_terms(cfg, command, command)
        np.testing.assert_allclose(delta + magnitude, [-0.05])


def test_slew_l2_uses_shared_command_range_without_channel_mean_or_square():
    cfg = EnvConfig(reward_profile="navigation", reward_smooth=0.15, reward_action=0.05)
    previous = jnp.array([[0.0, 0.0, 0.0, 0.5]] * 3)
    command = jnp.array([[1.0, 0, 0, 0.5], [0.0, 0, 0, 1.0], [1.0, 0, 0, 1.0]])
    slew, magnitude, delta_cost, magnitude_cost = navigation_smooth_terms(cfg, command, previous)
    np.testing.assert_allclose(slew, [1, 1, np.sqrt(2)])
    np.testing.assert_allclose(delta_cost, -0.15 * np.array([1, 1, np.sqrt(2)]))
    np.testing.assert_allclose(magnitude, [1, 0, 1])
    np.testing.assert_allclose(magnitude_cost, [-0.05, 0, -0.05])


def test_full_yaw_reversal_is_costlier_than_persistent_yaw_without_termination():
    cfg = EnvConfig(reward_profile="navigation", reward_smooth=0.15, reward_action=0.05)
    command = jnp.array([[0.0, 0.0, 1.0, 0.5]])
    _, terms, _ = navigation_reward_terms(
        **arguments(cfg=cfg, action=command, previous_action=command.at[0, 2].set(-1))
    )
    np.testing.assert_allclose(terms[0, 3], -0.5)
    assert terms[0, -1] == 0


def test_new_command_regularizer_keeps_terminal_and_other_groups():
    original = arguments(action=jnp.array([[0.0, 0.0, 1.0, 0.5]]))
    for success, collision in [(True, False), (False, True), (True, True)]:
        inputs = original | {"success": jnp.array([success]), "collision": jnp.array([collision])}
        _, before, _ = navigation_reward_terms(**inputs)
        _, after, _ = navigation_reward_terms(
            **(inputs | {"cfg": replace(inputs["cfg"], reward_smooth=0, reward_action=0)})
        )
        np.testing.assert_allclose(after[:, [0, 1, 2, 4]], before[:, [0, 1, 2, 4]])
        assert before[0, 3] < 0 and after[0, 3] == 0


@pytest.mark.parametrize("weight", [-0.01, float("nan"), float("inf")])
def test_action_magnitude_weight_rejects_invalid_values(weight: float):
    with pytest.raises(ValueError, match="Navigation reward weights"):
        EnvConfig(reward_profile="navigation", reward_action=weight)


def test_retired_costs_are_rejected_in_yaml_and_migrated_only_for_inference():
    old = EnvConfig(reward_profile="navigation").to_dict() | {
        "reward_yaw_effort": 0.2,
        "reward_yaw_saturation": 2,
        "yaw_saturation_threshold": 0.9,
    }
    with pytest.raises(ValueError, match="Unknown environment settings"):
        env_config(old)
    with pytest.warns(UserWarning, match="inference is unchanged"):
        restored = checkpoint_env_config(old)
    assert restored == EnvConfig(reward_profile="navigation")
    assert not set(old).difference(EnvConfig().to_dict()).intersection(restored.to_dict())


def test_old_navigation_reward_metadata_warns_without_changing_plant_or_actor_contract():
    old = EnvConfig(reward_profile="navigation").to_dict()
    old.pop("reward_revision")
    old.update(reward_tracking=1.0, reward_clearance=4.0, reward_clearance_distance=0.45)
    with pytest.warns(UserWarning, match="re-scored"):
        restored = checkpoint_env_config(old)
    assert restored.observation_size == 344 and restored.critic_observation_size == 434
    assert restored.drone == old["drone"] and restored.policy_hz == old["policy_hz"]
    assert restored.reward_tracking == 0.75
    assert restored.reward_clearance == 0.1 and restored.reward_clearance_distance == 0.5
    assert restored.reward_action == 0.05 and restored.reward_heading == 0.5
    assert old["reward_clearance"] == 4 and "reward_revision" not in old


def test_selected_model_keeps_all_reward_settings_without_migration():
    selected = EnvConfig(
        reward_profile="navigation",
        reward_revision="esdf_speed_v1",
        reward_tracking=0.75,
        reward_action=0.05,
        reward_heading=0.5,
    )
    assert checkpoint_env_config(selected.to_dict()) == selected


def test_discarded_v2_checkpoint_warns_and_uses_the_restored_speed_objective():
    discarded = EnvConfig(reward_profile="navigation").to_dict() | {
        "reward_revision": "esdf_brake_v2",
        "reward_tracking": 3.0,
    }
    with pytest.warns(UserWarning, match="esdf_speed_v1"):
        restored = checkpoint_env_config(discarded)
    assert restored.reward_revision == "esdf_speed_v1"
    assert restored.reward_tracking == 0.75
    assert restored.reward_action == 0.05 and restored.reward_heading == 0.5
    assert restored.observation_size == 344 and restored.critic_observation_size == 434


def test_legacy_checkpoint_keeps_its_reward_weights():
    old = EnvConfig(reward_profile="legacy", reward_esdf=0.3, reward_action=0.4).to_dict()
    old.pop("reward_revision")
    restored = checkpoint_env_config(old)
    assert restored.reward_esdf == 0.3 and restored.reward_action == 0.4


@pytest.mark.parametrize("speed", [0, -0.5, float("inf"), float("nan")])
def test_navigation_rejects_invalid_speed_normalization_ranges(speed: float):
    with pytest.raises(ValueError, match="desired speed range"):
        EnvConfig(reward_profile="navigation", desired_speed_min=speed)


def test_clearance_cost_is_local_bounded_and_monotonic():
    cfg = EnvConfig(reward_profile="navigation")
    distances = jnp.array([-1e6, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
    costs = np.asarray(
        navigation_esdf_terms(cfg, distances, jnp.ones_like(distances), jnp.ones_like(distances))
    )
    expected = -0.1 * np.expm1(5 * np.clip(0.5 - np.asarray(distances), 0, 0.5))
    np.testing.assert_allclose(costs, expected, rtol=1e-6)
    assert np.isfinite(costs).all() and np.all(np.diff(costs) >= 0)
    assert costs[0] == costs[1] == costs[2] and costs[-2] == costs[-1] == 0


def test_esdf_raises_only_near_obstacle_cost_when_above_reset_speed():
    cfg = EnvConfig(reward_profile="navigation")
    speed = jnp.array([0.0, 0.5, 1.0, 2.0, 3.0])
    close = navigation_esdf_terms(cfg, jnp.ones(5) * 0.1, speed, jnp.ones(5))
    base = -0.1 * np.expm1(2.0)
    np.testing.assert_allclose(close, base * np.array([1, 1, 1, 2, 3]), rtol=1e-6)
    distant = navigation_esdf_terms(cfg, jnp.ones(5), speed, jnp.ones(5))
    np.testing.assert_allclose(distant, 0)


@pytest.mark.parametrize(
    "collision,success,terminal", [(False, True, 80), (True, False, -80), (True, True, -80)]
)
def test_terminal_failure_has_priority(collision: bool, success: bool, terminal: float):
    _, terms, _ = navigation_reward_terms(
        **arguments(collision=jnp.array([collision]), success=jnp.array([success]))
    )
    assert terms[0, -1] == terminal


def test_closed_motion_has_no_progress_profit_and_waiting_has_no_bonus():
    positions = jnp.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.0, 0.0, 1.0]])
    collected = []
    for previous, position in zip(positions[:-1], positions[1:]):
        total, terms, _ = navigation_reward_terms(
            **arguments(pos=position[None], previous_pos=previous[None])
        )
        collected.append(np.asarray(terms[0]))
    assert np.sum(collected, axis=0)[0] <= 1e-6
    assert np.sum(collected) < 0
    waiting, terms, _ = navigation_reward_terms(**arguments())
    assert waiting[0] == -0.75 and not np.any(np.asarray(terms) > 0)


def test_slow_forward_fast_retreat_cannot_exploit_a_symmetric_progress_cap():
    cfg = EnvConfig(reward_profile="navigation")
    positions = [0, 0.04, 0.08, 0.12, 0]
    rewards = []
    for before, after in zip(positions[:-1], positions[1:]):
        _, terms, _ = navigation_reward_terms(
            **arguments(
                cfg=cfg,
                previous_pos=jnp.array([[before, 0, 1.0]]),
                pos=jnp.array([[after, 0, 1.0]]),
            )
        )
        rewards.append(float(terms[0, 0]))
    np.testing.assert_allclose(sum(rewards), 0, atol=2e-6)
    assert rewards[-1] < -cfg.reward_progress * cfg.dt


def test_consistent_forward_reverse_motion_is_costly_with_ppo_discount():
    cfg = EnvConfig(reward_profile="navigation")
    origin = jnp.array([[0.0, 0.0, 1.0]])
    advance = jnp.array([[0.1, 0.0, 1.0]])
    forward, _, _ = navigation_reward_terms(
        **arguments(pos=advance, previous_pos=origin, vel_b=jnp.array([[1.5, 0, 0]]))
    )
    reverse, _, _ = navigation_reward_terms(
        **arguments(pos=origin, previous_pos=advance, vel_b=jnp.array([[-1.5, 0, 0]]))
    )
    assert forward[0] + 0.99 * reverse[0] < 0
    assert cfg.dt == pytest.approx(1 / 15)


def test_navigation_is_jittable_and_legacy_checkpoints_keep_eleven_terms():
    values = arguments()
    cfg = values.pop("cfg")
    eager = reward_terms(cfg, *values.values())
    compiled = jax.jit(lambda *args: reward_terms(cfg, *args))(*values.values())
    np.testing.assert_allclose(eager[0], compiled[0], atol=1e-6)
    old = reward_terms(replace(cfg, reward_profile="legacy"), *values.values())
    assert old[1].shape == (1, 11)
    assert len(reward_names("legacy")) == 11
    assert reward_names("navigation") == ("progress", "tracking", "clearance", "smooth", "terminal")
