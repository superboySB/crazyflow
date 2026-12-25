"""Exercise the privileged feasibility check and its two deadline reports."""

from contextlib import closing
from unittest.mock import Mock

import numpy as np
import pytest

from aer.holdout import LAYOUTS, sample
from aer.physics import Flight
from aer.reference import HORIZON, diagnose, reference


@pytest.mark.parametrize("layout", LAYOUTS)
def test_attitude_and_hover(layout: str) -> None:
    """The diagnostic stays within the deployed action envelope and holds both goals."""
    scene, initial, goal, _ = sample(16, layout)
    commands = reference(scene, initial, goal, layout)
    assert commands.shape == (16, 4) and commands.dtype == np.float32
    assert (np.abs(commands) <= 1).all()
    at_goal = np.zeros_like(initial)
    at_goal[:, :3] = goal
    np.testing.assert_allclose(reference(scene, at_goal, goal, layout), 0, atol=1e-6)


def test_deadlines_and_contact() -> None:
    """Count every case, including interrupted hover and impact on the tenth tick."""
    cases = sample(6, "pillar")
    _, initial, goal, _ = cases
    flight = Mock()
    flight.reset.return_value = initial
    at_goal = np.zeros_like(initial)
    at_goal[:, :3] = goal

    def step(_action: np.ndarray) -> np.ndarray:
        t = flight.step.call_count
        state = at_goal.copy()
        # Two early successes. Row 2 reaches ten consecutive samples at tick 171.
        state[t < np.array([1, 161, 152, 1, 232, 241]), 3] = 0.6
        if t == 161:
            state[2, 3] = 0.6
        flight.trace = np.repeat(state[None, :, :3], 26, axis=0)
        if t == 10:
            flight.trace[12, 3, 2] = 0
        if t == 200:
            flight.trace[12, 5, 2] = 0
        return state

    flight.step.side_effect = step
    report = diagnose(flight, cases, "pillar")
    assert report["n"] == 6 and flight.step.call_count == HORIZON
    early, late = report["curve"]
    keys = ("seconds", "success", "collision", "timeout")
    assert tuple(early[key] for key in keys) == (8.5, 2, 1, 3)
    assert tuple(late[key] for key in keys) == (12, 3, 2, 1)
    assert early["both"] == late["both"] == 1


def test_real_flights() -> None:
    """Run each geometry with a single shared CPU simulator."""
    pytest.importorskip("crazyflow", exc_type=ImportError)
    with closing(Flight(sample(8, LAYOUTS[0])[1])) as flight:
        for layout in LAYOUTS:
            report = diagnose(flight, sample(8, layout), layout)
            assert all(row["success"] == 8 for row in report["curve"]), layout
