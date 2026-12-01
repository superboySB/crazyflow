"""Native controller calibration and historical deployment compatibility."""

import dataclasses
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.dynamics.first_principles import dynamics
from crazyflow.tof.config import EnvConfig
from crazyflow.tof.env import ToFEnv


@pytest.fixture(scope="module")
def native():
    return ToFEnv(
        EnvConfig(num_maps=1, native_controller_profile="native", domain_randomization=False),
        num_envs=4,
        device="cpu",
    )


def test_native_controller_and_plant_use_exported_dani_parameters(native):
    table = tomllib.loads((Path(__file__).parents[1] / "config/vehicle.toml").read_text())["cf21B_500"]
    assert native.controller_mass_nominal == pytest.approx(table["mass"])
    np.testing.assert_allclose(native.controller_mass, table["mass"], rtol=1e-7)
    np.testing.assert_allclose(native.controller_inertia, table["J"], rtol=1e-7)
    np.testing.assert_allclose(native.nominal_params.J, table["J"], rtol=1e-7)
    np.testing.assert_allclose(native.nominal_params.rotor_dyn_coef, [table["rotor_dyn_coef"]])
    np.testing.assert_allclose(native.nominal_params.drag_matrix, table["drag_matrix"])
    assert native.reference_max_thrust == pytest.approx(0.7753132942263113)
    assert native.cfg.policy_hz == 15
    assert native.cfg.physics_hz == 150
    assert native.observation_size == 344
    assert native.critic_observation_size == 434


def test_native_level_command_produces_weight_and_keeps_motor_lag_drag(native):
    data = native.template
    hover_fraction = native.controller_mass_nominal * 9.81 / native.reference_max_thrust
    command = jnp.tile(jnp.array([0., 0., 0., hover_fraction]), (4, 1))
    rpm = native._controller(data, command)[:, 0]
    coefficients = native.nominal_params.rpm2thrust
    force = coefficients[..., 0] + coefficients[..., 1]*rpm + coefficients[..., 2]*rpm**2
    np.testing.assert_allclose(force.sum(-1), native.controller_mass_nominal*9.81, rtol=1e-6)
    np.testing.assert_allclose(rpm, np.broadcast_to(np.asarray(rpm[:, :1]), rpm.shape), atol=1e-5)

    p = native.nominal_params
    params = {name: getattr(p, name) for name in (
        "mass", "L", "prop_inertia", "gravity_vec", "J", "J_inv", "rpm2thrust",
        "rpm2torque", "mixing_matrix", "drag_matrix", "rotor_dyn_coef",
    )}
    arguments = (jnp.array([[0., 0., 1.]]), jnp.array([[0., 0., 0., 1.]]),
                 jnp.array([[1., 0., 0.]]), jnp.zeros((1, 3)), rpm[:1], rpm[:1]*.8)
    _, _, acceleration, _, rotor_acceleration = dynamics(*arguments, **params)
    assert float(acceleration[0, 0]) < 0  # Native aerodynamic drag survives.
    assert np.all(np.asarray(rotor_acceleration) > 0)  # Finite motor rise dynamics survive.


def test_missing_profile_retains_historical_controller_and_native_supports_identified_J(native):
    assert EnvConfig().native_controller_profile == "reference"
    old = ToFEnv(EnvConfig(num_maps=1, domain_randomization=False), num_envs=4, device="cpu")
    assert old.controller_mass_nominal == .049
    np.testing.assert_allclose(old.controller_inertia, [2.16e-5, 2.16e-5, 4.33e-5])
    np.testing.assert_allclose(old.controller_mass, .049)
    assert old.reference_max_thrust == native.reference_max_thrust

    # Identified tables may have a symmetric, non-diagonal physical inertia.
    identified_J = [[2.5e-5, 1e-6, 0.], [1e-6, 2.8e-5, 0.], [0., 0., 4.9e-5]]
    identified = ToFEnv(
        dataclasses.replace(native.cfg, model_params={"J": identified_J}),
        num_envs=4,
        device="cpu",
    )
    np.testing.assert_allclose(identified.controller_inertia, identified_J)
    assert np.isfinite(np.asarray(jax.jit(identified._controller)(identified.template,
                          jnp.tile(jnp.array([.01, -.01, .02, .55]), (4, 1))))).all()
