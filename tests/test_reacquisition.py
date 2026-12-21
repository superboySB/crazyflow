import numpy as np
import pytest

from scripts import analyze_reacquisition as audit

REFERENCE = np.array([4.0, 0.0])
GEOMETRY = {"direct_m": 4.0, "entry_m": 1.0, "exit_m": 2.0}


def make_row(poses, wp, guard=(), reason="model_stop", success=False):
    commands = [
        {
            "waypoint": point,
            "base": [0.1, 0.0, 0.0],
            "issued_action3": [0.1, 0.04 if k in guard else 0.0, -0.2],
        }
        for k, point in enumerate(wp)
    ]
    return {
        "poses": poses,
        "commands": commands,
        "termination": reason,
        "metrics": {"success": success},
    }


def test_heading_and_motion_do_not_create_world_drift():
    # At +90 degrees body right points along world +X.
    poses = [[0, 0, 0, 0], [1, 1, 0, np.pi / 2], [2, 1, 0, np.pi], [3, 0, 0, 0]]
    row = make_row(poses, [[4, 0], [-1, 3], [-2, -1]], guard=[1], success=True)
    d = audit.diagnose(row, REFERENCE, GEOMETRY)
    assert d["outcome"] == "success"
    assert d["terminal_band"] == "beyond"
    assert d["flags"]["ever_beyond_exit"]
    assert d["values"]["guard_steps"] == 1
    for obs in d["observations"].values():
        assert obs["drift_m"] == pytest.approx(0)
        assert obs["error_m"] == pytest.approx(0)
        assert obs["bearing_deg"] == pytest.approx(0)


def test_after_last_intervention_uses_at_most_four_observations():
    poses = [[0, 0, 0, 0]] * 9
    row = make_row(
        poses, [[2, 0], [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [8, 0], [9, 0]], guard=[0, 2]
    )
    d = audit.diagnose(row, REFERENCE, GEOMETRY)
    phases = d["observations"]
    assert phases["before_paired"]["forward_bias_m"] == -2.0
    assert phases["intervention_paired"]["forward_bias_m"] == -1.0
    assert phases["release"]["forward_bias_m"] == 0.0
    assert phases["after"]["forward_bias_m"] == 2.5
    assert phases["last"]["forward_bias_m"] == 5.0
    assert d["terminal_band"] == "before"


def test_unobserved_release_and_stall():
    row = make_row([[0, 0, 0, 0]] * 9, [[2, 1]] * 8, guard=range(8), reason="max_steps")
    d = audit.diagnose(row, REFERENCE, GEOMETRY)
    assert d["flags"]["stalled"]
    assert "after" not in d["observations"]
    assert "before_paired" not in d["observations"]
    assert d["values"]["tail_net_m"] == 0
    assert d["observations"]["start"]["bearing_deg"] == pytest.approx(np.degrees(np.arctan(0.5)))
    assert d["outcome"] == "timeout"


def test_no_correction_and_undefined_angle():
    row = make_row([[0, 0, 0, 0], [1, 0, 0, 0]], [[0, 0]])
    d = audit.diagnose(row, REFERENCE, GEOMETRY)
    assert d["terminal_band"] == "along"
    assert not d["flags"]["guarded"]
    assert set(d["observations"]) == {"start", "last"}
    assert d["observations"]["last"]["bearing_deg"] is None
    assert audit.summarize([d])["phases"]["last"]["bearing_deg"] is None
    with pytest.raises(ValueError, match="reference"):
        audit.diagnose(row, REFERENCE + 1, GEOMETRY)
    row["poses"] = []
    with pytest.raises(ValueError, match="poses"):
        audit.diagnose(row, REFERENCE, GEOMETRY)


def flight(key, positions, bias, reached=True, success=True):
    row = make_row(
        [[x, 0, 0, 0] for x in positions],
        [[4 - x + bias, 0] for x in positions[:-1]],
        success=success,
    )
    return {
        "start": key,
        "scene": "room-" + str(key),
        "id": str(key),
        "seed": 1,
        "visible": True,
        "reached": reached,
        **audit.diagnose(row, REFERENCE, GEOMETRY),
    }


def test_only_score_joint_crossings_with_observed_waypoints():
    crossed = [0, 1, 2, 2, 2.1, 2.2, 2.3, 2.4]
    a = [
        flight(1, crossed, 0.5),
        flight(2, crossed, 1),
        flight(3, crossed, 2),
        flight(4, crossed, 0.5),
    ]
    b = [
        flight(1, crossed, 0),
        flight(2, [0, 1, 2], 0),
        flight(3, [0, 1], 0, False, False),
        flight(4, [0, 2.1, 2.2], 0),
    ]
    result = audit.paired_summary(a, b)
    assert result["flights"] == 4
    assert result["crossed"] == {"a": 4, "b": 3, "both": 3, "a_only": 1, "b_only": 0}
    assert result["reached"]["a_only"] == 1
    assert result["crossed_success"]["both"] == 3
    assert result["at_exit"]["flights"] == 2
    error = result["at_exit"]["range_abs_m"]
    assert error["n"] == 2 and error["rooms"] == 2
    assert error["delta"] == 0.5 and error["ci95"] == [0.5, 0.5]
    assert result["one_second"]["flights"] == 1
    b[0]["seed"] = 0
    with pytest.raises(ValueError, match="Mismatched evaluation"):
        audit.paired_summary(a, b)


def test_undefined_bearing_excluded_for_both_policies():
    a = flight(0, [0, 2, 3], -2)
    b = flight(0, [0, 2, 3], 1)
    result = audit.paired_summary([a], [b])
    assert "bearing_deg" not in result["at_exit"]
    assert result["at_exit"]["range_abs_m"]["a"] == 2.0
    assert result["at_exit"]["range_abs_m"]["b"] == 1.0
    assert result["one_second"] == {"flights": 0}
