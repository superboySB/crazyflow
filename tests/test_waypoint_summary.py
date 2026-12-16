"""Regression tests for seed-paired waypoint and collision comparisons."""

import numpy as np
import pytest

from scripts.summarize_waypoint import paired, stats


def row(reason, sr):
    return {
        "termination": reason,
        "sr": sr,
        "spl": 0.8 * sr,
        "steps": 7,
        "distance": 0.5,
        "changed": sr,
        "reached": sr,
    }


def test_collisions_are_paired_and_not_all_recoveries_count_as_success():
    ok = row("model_stop", 1)
    miss = row("model_stop", 0)
    collision = row("collision", 0)
    first = {"a": ok, "b": miss, "c": collision}
    second = {"a": collision, "b": collision, "c": ok}
    results = paired(
        [first], [second], ["a", "b", "c"], np.array([[2, 0], [0, 2]]), np.array([0, 0, 1])
    )
    assert results["pairs"] == {
        "won": 1,
        "lost": 1,
        "avoided_collisions": 2,
        "new_collisions": 1,
        "collision_to_success": 1,
    }
    assert results["sr"]["delta"] == 0
    assert results["collision_rate"]["delta"] == pytest.approx(-1 / 3)
    summary = stats(list(first.values()))
    assert summary["reached"] == 1 and summary["false_stops"] == 1
    assert summary["episodes_changed"] == 1 and summary["actions"] == 21


def test_unknown_terminal_is_rejected():
    with pytest.raises(ValueError, match="termination"):
        stats([row("other", 0)])
