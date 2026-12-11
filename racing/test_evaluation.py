"""Small regression tests for full-flight failure and metric semantics."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from racing.config import Config
from racing.evaluate import make_rollout, summarize_arrays
from racing.task import RacingTask


class DriftPhysics:
    hover_rpm = 10000.0
    max_thrust = 0.8

    def __init__(self, drift, nonfinite=False):
        self.drift, self.nonfinite = jnp.asarray(drift), nonfinite

    def rpm_for_thrust(self, thrust):
        return jnp.ones(thrust.shape + (4,)) * self.hover_rpm

    def step(self, x, command):
        x = x.at[:, 0].add(self.drift)
        return x.at[1, 0].set(jnp.nan) if self.nonfinite else x


def task(physics):
    n = 6
    ref = {
        "p": jnp.tile(jnp.array([0.0, 0.0, 1.0]), (n, 1)),
        "q": jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0]), (n, 1)),
        "v": jnp.zeros((n, 3)),
        "w": jnp.zeros((n, 3)),
        "u": jnp.tile(jnp.array([0.4, 0.0, 0.0, 0.0]), (n, 1)),
    }
    return RacingTask(replace(Config(), episode_steps=1), ref, physics)


def test_full_flight_freezes_first_failure_and_ignores_training_timeout():
    environment = task(DriftPhysics([0.0, 0.6, 0.1]))
    initial = environment.initial(jax.random.PRNGKey(0), 3, random_phase=False, perturb=False)

    def policy(x):
        return jnp.zeros((x.shape[0], 4))

    result = jax.jit(make_rollout(environment, policy, steps=5))(initial)
    np.testing.assert_allclose(result["state"][:, 1, 0], [0.0, 0.6, 1.2, 1.2, 1.2, 1.2])
    np.testing.assert_array_equal(result["alive"][:, 1], [True, True, False, False, False, False])
    np.testing.assert_array_equal(result["first_failure_step"], [5, 2, 5])
    np.testing.assert_allclose(result["state"][-1, 2, 0], 0.5)
    assert bool(result["alive"][-1, 2])


def test_nonfinite_candidate_is_failure_with_finite_saved_terminal_state():
    environment = task(DriftPhysics([0.0, 0.0, 0.0], nonfinite=True))
    initial = environment.initial(jax.random.PRNGKey(1), 3, random_phase=False, perturb=False)
    result = jax.jit(make_rollout(environment, lambda x: jnp.zeros((3, 4)), steps=5))(initial)
    assert bool(jnp.all(jnp.isfinite(result["state"])))
    assert not bool(result["alive"][-1, 1])
    assert int(result["first_failure_step"][1]) == 1


def test_successful_and_prefailure_statistics_include_terminal_step():
    pos = np.array([[0.0, 0.1, 0.2], [0.1, 0.5, 0.2], [0.2, 1.2, 0.2], [0.3, 99.0, 0.2]])
    alive = np.array([[1, 1, 1], [1, 1, 1], [1, 0, 1], [1, 0, 1]], dtype=bool)
    errors = {key: pos.copy() for key in ("pos", "rot", "vel", "ang")}
    summary = summarize_arrays(errors, alive, np.array([3, 2, 3]), 0.01)
    assert summary["policy"]["success_rate"] == 0.5
    assert summary["policy"]["successful_position_mean_m"] == 0.2
    assert summary["policy"]["successful_position_max_m"] is None
    np.testing.assert_allclose(summary["policy"]["flown_s"], 0.025)
    all_pos = summary["all_rollouts_before_first_failure"]["pos"]
    np.testing.assert_allclose(all_pos["mean_over_rollout_means"], 0.4)
    np.testing.assert_allclose(all_pos["mean_over_valid_frames"], 2.6 / 7)
    assert all_pos["worst_valid_frame"] == 1.2
    np.testing.assert_allclose(summary["nominal"]["full_flight_position_rmse_m"], np.sqrt(0.14 / 4))


def test_no_success_reports_null_instead_of_nan_or_survivor_claim():
    errors = {key: np.ones((3, 2)) for key in ("pos", "rot", "vel", "ang")}
    alive = np.array([[True, True], [False, False], [False, False]])
    summary = summarize_arrays(errors, alive, np.ones(2, dtype=int), 0.01)
    assert summary["policy"]["successful_rollouts"] == 0
    assert summary["policy"]["successful_position_mean_m"] is None
    assert summary["nominal"]["full_flight_position_rmse_m"] is None
    assert summary["nominal"]["pre_failure_position_rmse_m"] == 1.0
