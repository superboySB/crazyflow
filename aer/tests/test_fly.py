"""Check the single-command loop independently of the physics backend."""

from unittest.mock import Mock, patch

import numpy as np
import pytest

from aer.evaluate import HOLD
from aer.fly import fly
from aer.pilot import Command
from aer.task import HZ, attitude, sample


@pytest.mark.parametrize("collision", [False, True])
@pytest.mark.parametrize("count", [512, 1024])
def test_fly(collision: bool, count: int) -> None:
    """Distinguish a sustained hover, interrupted stop signal and mid-tick impact."""
    _, initial, targets, _ = sample(count, "validation", layout="mixed")
    sim = Mock(state=initial[4:5])
    end = np.zeros((1, 12), np.float32)
    end[0, :3] = targets[5]
    sim.step.return_value = end
    sim.trace = np.repeat(end[None, :, :3], 26, axis=0)
    if collision:
        sim.trace[9, 0, 2] = 0
    normalized = np.array([0.1, -0.1, 0.2, 0], np.float32)
    command = attitude(normalized)
    pilot = Mock(
        side_effect=[
            Command(command, probability, normalized) for probability in [1, 0] + [0.5] * HOLD
        ]
    )
    with patch("aer.fly.Flight", return_value=sim):
        report = fly(pilot, room=2, count=count)
    assert report["ticks"] == (1 if collision else HOLD + 2)
    assert report["simulated_s"] == report["ticks"] / HZ
    assert report["collision"] is collision
    assert report["stop_confirmed"] is not collision
    assert report["hover_confirmed_at"] == (None if collision else "blue")
    assert report["distance_to_hover_point_m"]["blue"] == 0
    sim.close.assert_called_once()
    np.testing.assert_array_equal(sim.step.call_args.args[0], command[None])
    rgb, onboard, previous = pilot.call_args_list[0].args
    assert rgb.shape == (3, 64, 96) and rgb.dtype == np.uint8 and previous is None
    np.testing.assert_array_equal(onboard, initial[4, 2:])
    if not collision:
        np.testing.assert_array_equal(pilot.call_args.args[2], normalized)
