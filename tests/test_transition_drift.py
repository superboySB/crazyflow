import math

import pytest

from scripts.diagnose_transition import residual, summarize


def test_ego_translation_and_clockwise_rotation_cancel():
    assert residual((4, 2), (1, 1, math.pi / 2), (1, -3)) == pytest.approx((0, 0))
    assert residual((4, 0), (1, 0, 0), (2, 0)) == pytest.approx((1, -1))
    assert residual((4, 0), (1, 0, 0), (0, 4)) == pytest.approx((5, 1))


def test_one_trial_one_vote_and_missing_stop_waypoint():
    def row(waypoints, entry):
        return {
            "commands": [{"waypoint": (r, 0), "realized_delta3": (0, 0, 0)} for r in waypoints],
            "reach": {"decision_only_first_step": entry},
            "outcome": "success",
        }

    result = summarize({1: row([1, 2, 3, 4, 5], 1), 2: row([4, 1], 2), 3: row([1], None)})
    assert result["adjacent_trials"] == 2
    assert result["median_jump"] == 2
    assert result["median_radial"] == -1
    assert result["net_radial"] == 0.5
    assert result["entry_range_n"] == 1
    assert result["entry_range"] == 2
    assert result["post_entry_n"] == 1
    assert result["post_entry_sum"] == 3
