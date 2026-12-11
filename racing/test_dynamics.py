"""Physical invariants and derivative checks; run inside the racing Docker."""

from __future__ import annotations

import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.control.mellinger import body_rate2force_torque, force_torque2rotor_vel
from crazyflow.dynamics.first_principles import dynamics as native_dynamics
from crazyflow.sim.integration import _integrate_symplectic
from racing.dynamics import CrazyfliePhysics, _quaternion_step


@pytest.fixture(scope="module")
def physics():
    return CrazyfliePhysics()


def hover_state(physics):
    return jnp.concatenate(
        (
            jnp.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
            jnp.zeros(6),
            physics.rpm_for_thrust(physics.mass * 9.81),
        )
    )


def test_hover_and_reference_rpm(physics):
    state = hover_state(physics)
    command = jnp.array([physics.mass * 9.81, 0.0, 0.0, 0.0])
    result = jax.lax.fori_loop(0, 100, lambda _, x: physics.step(x, command), state)
    np.testing.assert_allclose(result[:13], state[:13], atol=4e-6, rtol=0)
    np.testing.assert_allclose(result[13:], state[13:], atol=0.003, rtol=0)
    assert physics.mass == pytest.approx(0.0434)
    assert physics.max_thrust == pytest.approx(0.8)
    assert physics.rpm_for_thrust(jnp.ones((2, 3))).shape == (2, 3, 4)


def test_rotor_lag_and_ctbr_control_order(physics):
    state = hover_state(physics)
    command = jnp.array([physics.max_thrust * 0.8, 0.0, 0.0, 0.0])
    target = physics.motor_command(state, command)
    actual = physics.step(state, command)
    assert bool(jnp.all(actual[13:] > state[13:]))
    assert bool(jnp.all(actual[13:] < target))
    assert actual[9] > state[9]
    for axis in range(3):
        turn = jnp.array([physics.mass * 9.81, 0.0, 0.0, 0.0]).at[axis + 1].set(0.3)
        result = physics.step(state, turn)
        assert float(result[10 + axis]) > 0.0


def _native_substep(physics, state, command):
    native_command = jnp.concatenate((command[1:], command[:1]))
    force, torque, _ = body_rate2force_torque(
        state[3:7],
        state[10:13],
        native_command,
        ctrl_freq=physics.controller_frequency,
        **physics.control_params,
    )
    rotor_cmd = force_torque2rotor_vel(force, torque, **physics.allocation_params)
    rotor_cmd = jnp.clip(rotor_cmd, 0.0, physics.max_rpm)
    _, _, acc, ang_acc, rpm_acc = native_dynamics(
        state[:3],
        state[3:7],
        state[7:10],
        state[10:13],
        rotor_cmd,
        rotor_vel=state[13:],
        **physics.params,
    )
    parts = _integrate_symplectic(
        state[:3],
        state[3:7],
        state[7:10],
        state[10:13],
        state[13:],
        acc,
        ang_acc,
        rpm_acc,
        physics.physics_dt,
    )
    return jnp.concatenate(parts)


def test_exact_native_forward_composition_and_batch(physics):
    state = hover_state(physics).at[:3].set(jnp.array([0.1, 0.2, -1.0]))
    state = state.at[7:13].set(jnp.array([0.2, -0.1, 0.3, 0.4, -0.2, 0.15]))
    command = jnp.array([0.48, -0.1, 0.15, 0.2])
    expected = state
    for _ in range(physics.substeps):
        expected = _native_substep(physics, expected, command)
    actual = physics.step(state, command)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=0.002)
    # Free-flight negative altitude is deliberately retained, rather than floor-clipped.
    assert float(actual[2]) < 0
    batch = physics.step(jnp.stack((state, state)), jnp.stack((command, command)))
    np.testing.assert_allclose(batch, jnp.stack((actual, actual)), rtol=2e-6, atol=0.002)
    np.testing.assert_allclose(jnp.linalg.norm(batch[:, 3:7], axis=-1), 1.0, atol=2e-7)


def test_hover_derivatives_are_finite_and_nonzero(physics):
    state = hover_state(physics)
    command = jnp.array([physics.mass * 9.81, 0.0, 0.0, 0.0])
    state_jac, action_jac = jax.jacfwd(physics.step, argnums=(0, 1))(state, command)
    assert bool(jnp.isfinite(state_jac).all())
    assert bool(jnp.isfinite(action_jac).all())
    assert float(action_jac[9, 0]) > 0
    assert float(action_jac[3, 1]) > 0
    # A quaternion SO(3) update must retain its true derivative at zero angular velocity.
    quaternion_jac = jax.jacrev(lambda w: _quaternion_step(state[3:7], w, 0.002))(jnp.zeros(3))
    np.testing.assert_allclose(quaternion_jac[:3], 0.001 * jnp.eye(3), atol=1e-9)
    reverse = jax.grad(lambda u: jnp.sum(physics.step(state, u)[:13] ** 2))(command)
    assert bool(jnp.isfinite(reverse).all())


def test_action_directional_derivative_matches_finite_difference(physics):
    state = hover_state(physics).at[7:13].set(jnp.array([0.2, -0.1, 0.1, 0.15, -0.2, 0.1]))
    command = jnp.array([0.48, 0.3, -0.25, 0.2])
    direction = jnp.array([0.1, 0.2, -0.15, 0.1])
    weight = jnp.linspace(0.2, 1.4, 13)
    def objective(u):
        return jnp.dot(physics.step(state, u)[:13], weight)

    analytic = jnp.dot(jax.grad(objective)(command), direction)
    eps = 0.002
    numerical = (objective(command + eps * direction) - objective(command - eps * direction)) / (
        2 * eps
    )
    np.testing.assert_allclose(analytic, numerical, rtol=0.015, atol=2e-5)


def test_metadata_and_bad_shapes(physics):
    import json

    json.dumps(physics.metadata(), allow_nan=False)
    assert physics.metadata()["gain_overrides"] == {
        name: [0.0, 0.0, 0.0] for name in ("kR", "ki_m", "kd_omega")
    }
    with pytest.raises(ValueError, match="Expected state"):
        physics.step(jnp.zeros(13), jnp.zeros(4))
    with pytest.raises(ValueError, match="identical leading"):
        physics.step(jnp.zeros((2, 17)), jnp.zeros(4))
