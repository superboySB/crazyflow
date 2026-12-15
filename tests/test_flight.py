"""Exercise the real Crazyflow physics and controller on a CPU."""

import numpy as np
import pytest

from scale_nav.flight import Flight
from scale_nav.geometry import realized


@pytest.fixture(scope="module")
def flight():
    return Flight(device="cpu")


def test_reset_clears_motion_and_attitude_integrators(flight):
    pose = [1, 2, 0.55, 2.2]
    initial = flight.reset(pose)
    np.testing.assert_allclose(initial, pose, atol=1e-6)
    first = flight.step([0.08, 0.012, -0.11])
    flight.step([0.12, -0.015, 0.04])
    np.testing.assert_allclose(flight.reset(pose), initial, atol=1e-6)
    assert int(flight.sim.data.core.steps.item()) == 0
    assert not flight.sim.data.core.mjx_synced.item()
    np.testing.assert_allclose(flight.step([0.08, 0.012, -0.11]), first, atol=1e-6)


def test_hover_and_clock(flight):
    pose = flight.reset([1, -2, 0.5, 1.2])
    for i in range(1, 9):
        path = flight.step([0, 0, 0])
        assert path.shape == (125, 4)
        np.testing.assert_allclose(path - pose, 0, atol=1e-4)
        assert flight.sim.data.core.steps.item() == 125 * i
        assert flight.sim.data.controls.state.steps.item() == 125 * i - 5
        assert flight.sim.time.item() == 0.25 * i


@pytest.mark.parametrize("yaw", [0, np.pi / 2, -np.pi / 2, -np.pi + 0.02])
def test_actions_and_yaw_wrap(flight, yaw):
    # Explicit expected world axes at yaw=0. Rotate these with the initial yaw.
    c, s = np.cos(yaw), np.sin(yaw)
    basis = np.array([[c, s], [s, -c]])
    for axis, action in enumerate(np.eye(3) * 0.1):
        start = flight.reset([0, 0, 0.45, yaw])
        path = flight.step(action)
        actual = realized(start, path[-1])
        assert 0.015 < actual[axis] < 0.12
        assert np.max(np.abs(np.delete(actual, axis))) < 0.002
        if axis < 2:
            assert np.dot(path[-1, :2], basis[axis]) > 0.015
        assert np.max(np.abs(path[:, 2] - start[2])) < 0.005


def test_strict_command_contract(flight):
    flight.reset([0, 0, 0.6, 0])
    for invalid in ([0, 0], [np.nan, 0, 0], [0, 0, np.inf], np.zeros((1, 3))):
        with pytest.raises(ValueError):
            flight.step(invalid)
    assert flight.sim.data.core.steps.item() == 0
    with pytest.raises(ValueError):
        flight.reset([0, 0, -0.1, 0])
