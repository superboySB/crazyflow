"""Read cf21B_500 physical and control parameters independently of any learned task."""

import tomllib
from pathlib import Path

import numpy as np

from crazyflow.control import load_fn_params
from crazyflow.control.mellinger import attitude2force_torque, force_torque2rotor_vel
from crazyflow.drones import Drone
from crazyflow.dynamics import Dynamics, load_params


def validate_model(model_params: dict) -> None:
    """Reject invalid shapes, non-physical inertias and non-invertible thrust curves."""
    reference = load_params(Dynamics.first_principles, Drone.cf21B_500)
    for key, value in model_params.items():
        if key not in reference or key == "J_inv" or not np.isfinite(value).all():
            raise ValueError(f"Invalid first_principles parameter {key}")
        shapes = {np.shape(reference[key])}
        if key in ("rpm2thrust", "rpm2torque"):
            shapes |= {(1, 3), (4, 3)}
        if key == "rotor_dyn_coef":
            shapes |= {(1, 4), (4, 4)}
        if key in ("L", "prop_inertia"):
            shapes |= {(1,), (4,)}
        if np.shape(value) not in shapes:
            raise ValueError(f"Wrong shape for {key}: {np.shape(value)}")
        array = np.asarray(value)
        if key in ("mass", "L", "prop_inertia", "thrust_max") and np.any(array <= 0):
            raise ValueError(f"{key} must be positive")
        if key in ("thrust_min", "rotor_dyn_coef") and np.any(array < 0):
            raise ValueError(f"{key} must be nonnegative")
        if key == "J" and (not np.allclose(array, array.T) or np.linalg.eigvalsh(array).min() <= 0):
            raise ValueError("J must be symmetric positive definite")
        if key == "drag_matrix" and (
            not np.allclose(array, array.T) or np.linalg.eigvalsh(array).max() > 1e-8
        ):
            raise ValueError("drag_matrix must be symmetric negative semidefinite")
    effective = reference | model_params
    if effective["thrust_min"] >= effective["thrust_max"]:
        raise ValueError("thrust_min must be below thrust_max")
    curve = np.atleast_2d(effective["rpm2thrust"])
    c, b, a = curve[:, 0], curve[:, 1], curve[:, 2]
    forces = np.array([0.0, effective["thrust_max"]])
    discriminant = b[:, None] ** 2 - 4 * a[:, None] * (c[:, None] - forces)
    if np.any(a <= 0) or np.any(discriminant < 0):
        raise ValueError("rpm2thrust must have a real quadratic inverse from zero to max thrust")
    rpm = (-b[:, None] + np.sqrt(discriminant)) / (2 * a[:, None])
    if not np.isfinite(rpm).all() or np.any(rpm < 0):
        raise ValueError("rpm2thrust inverse must produce finite nonnegative RPM")


def load_calibration(
    model_params: str | Path = "config/vehicle.toml",
    controller_params: str | Path = "config/controller.toml",
) -> tuple[dict, dict]:
    """Load complete TOML tables, leaving J_inv for the consuming JAX code to derive."""
    model = tomllib.loads(Path(model_params).read_text())["cf21B_500"]
    expected = set(load_params(Dynamics.first_principles, Drone.cf21B_500)) - {"J_inv"}
    if set(model) != expected:
        raise ValueError(f"Missing or unexpected cf21B_500 fields: {sorted(expected ^ set(model))}")
    validate_model(model)
    controller = tomllib.loads(Path(controller_params).read_text())
    functions = {"attitude": attitude2force_torque, "force_torque": force_torque2rotor_vel}
    if set(controller) != set(functions):
        raise ValueError("Provide both [attitude] and [force_torque] in the controller table")
    for section, fn in functions.items():
        reference = load_fn_params(fn, Drone.cf21B_500)
        values = controller[section]
        if set(values) != set(reference):
            raise ValueError(
                f"Missing or unexpected {section} fields: {set(reference) ^ set(values)}"
            )
        for key, value in values.items():
            if np.shape(value) != np.shape(reference[key]) or not np.isfinite(value).all():
                raise ValueError(f"Invalid controller parameter {section}.{key}")
    return model, controller
