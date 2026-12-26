from pathlib import Path

import numpy as np
import pytest

from crazyflow.calibration import load_calibration, validate_model
from crazyflow.drones import Drone
from crazyflow.dynamics import Dynamics, load_params


def test_vehicle_matches_crazyflow():
    vehicle, _ = load_calibration()
    default = load_params(Dynamics.first_principles, Drone.cf21B_500)
    for name, value in vehicle.items():
        np.testing.assert_allclose(default[name], value, rtol=1e-6)


def test_fitted_vehicle_does_not_change_control(tmp_path):
    template = Path("config/vehicle.toml").read_text()
    path = tmp_path / "fitted.toml"
    path.write_text(template.replace("mass = 0.0434", "mass = 0.0445"))
    vehicle, controller = load_calibration(path)
    assert vehicle["mass"] == 0.0445
    assert controller == load_calibration()[1]
    with pytest.raises(ValueError, match="symmetric positive definite"):
        validate_model(vehicle | {"J": np.zeros((3, 3))})
    with pytest.raises(ValueError, match="thrust_min"):
        validate_model(vehicle | {"thrust_min": 2.0})
