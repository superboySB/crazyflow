"""Decision-only STOP attribution with synthetic poses. No GPU or rendered frames."""

from types import SimpleNamespace

import numpy as np
import pytest

from aer_pear import arrival


def flight(turns, end, success=False):
    # Only the specified decisions can be acted on. Pose 4 is the post-action tail.
    return {
        "id": "flight",
        "turns": [{"start": start, "code": code, "stop_prob": p} for start, code, p in turns],
        "flight": {
            "poses": [[i, 0, 0.35, 0] for i in range(5)],
            "floor_y_m": 2,
            "termination": end,
            "metrics": {"success": success},
        },
    }


@pytest.mark.parametrize("end", ["collision", "max_steps", "turn_limit"])
def test_no_mid_action_or_terminal_credit(monkeypatch, end):
    checked = []

    def can_stop(task, mesh, pose, floor):
        checked.append(pose[0])
        return pose[0] in (1, 3, 4)

    monkeypatch.setattr(arrival, "_can_stop", can_stop)
    record = flight([(0, 4, 0), (2, 6, 0.2)], end)
    result = arrival._arrival(record, None, None)
    assert checked == [0, 2]
    stats = arrival._stats([result])
    assert stats["never_stoppable"] == 1 and stats["missed_stop"] == 0
    assert stats["first_stop_prob"]["n"] == 0 and stats["first_stop_prob"]["mean"] is None


def test_one_probability_per_episode_and_late_stop(monkeypatch):
    monkeypatch.setattr(arrival, "_can_stop", lambda task, mesh, pose, floor: pose[0] in (1, 2))
    logs = [
        flight([(0, 4, 0), (1, 0, 0.8)], "model_stop", True),
        flight([(0, 4, 0), (1, 4, 0.1), (2, 0, 0.9)], "model_stop", True),
        flight([(1, 6, 0.3), (3, 0, 0.9)], "model_stop"),
        flight([(1, 6, 0)], "collision"),
        flight([(0, 0, 0.7)], "model_stop"),
    ]
    stats = arrival._stats([arrival._arrival(r, None, None) for r in logs])
    assert stats["ever_stoppable"] == 4 and stats["successes"] == 2
    assert stats["stopped_at_first"] == 1 and stats["never_stoppable"] == 1
    assert stats["stoppable_decisions"] == 5 and stats["missed_stop"] == 2
    assert stats["missed_by_termination"] == {"model_stop": 1, "collision": 1}
    assert stats["first_stop_prob"]["n"] == 4 and stats["first_stop_prob"]["mean"] == 0.3
    logs[-1]["flight"]["metrics"]["success"] = True
    with pytest.raises(ValueError, match="STOP mismatch"):
        arrival._arrival(logs[-1], None, None)


def test_official_footprint_and_doorway_contracts():
    pytest.importorskip("awm.habitat_extensions.semantic_goal")
    pose = [0.0, -2.0, 0.35, 0.0]
    # Habitat x,z = (0,2). Facing +x extends reach by 0.18 m along the spine.
    task = {
        "target_mode": "object",
        "scan_body_radius_m": 0.25,
        "scan_body_offset_m": 0.18,
        "target_contract": {
            "semantic_target_footprint_world_xz": [
                [1.6, 1.9],
                [2, 1.9],
                [2, 2.1],
                [1.6, 2.1],
            ],
            "success_condition": {"max_distance_m": 1.25},
        },
    }
    assert arrival._can_stop(task, None, pose, 2)
    assert not arrival._can_stop(task, None, [*pose[:3], np.pi / 2], 2)
    door = {
        "target_mode": "doorway",
        "goal_xyz": [0.5, 2, 2],
        "target_contract": {
            "success_condition": {"type": "distance_to_navigation_goal", "max_distance_m": 1.25}
        },
    }
    mesh = SimpleNamespace(snap=lambda p: p, distance=lambda p, q: 1.25)
    assert not arrival._can_stop(door, mesh, pose, 2)
    mesh.distance = lambda p, q: 1.249
    assert arrival._can_stop(door, mesh, pose, 2)


def test_cli_rejects_overwriting_input(tmp_path):
    tasks = tmp_path / "tasks.json"
    run = tmp_path / "forward"
    for out in (tasks, run / "stats.json"):
        with pytest.raises(SystemExit):
            arrival.main(["--tasks", str(tasks), "--runs", f"rule={run}", "--out", str(out)])


def test_replay_rejects_changed_control_or_contact():
    from copy import deepcopy

    original = {
        "case_id": "t",
        "scene": "r",
        "poses": [[0, 0, 0.35, 0], [0, 0, 0.35, 0]],
        "floor_y_m": 0,
        "termination": "collision",
        "path_length_m": 0,
        "elapsed_s": 0.003,
        "commands": [
            {
                "issued_action3": [0.01, 0, 0],
                "realized_delta3": [0, 0, 0],
                "collision_tick": 2,
                "collision_tick_fraction": 0.5,
            }
        ],
        "metrics": {
            "success": False,
            "spl": 0,
            "reference_distance_m": 4,
            "final_distance_m": 4,
            "semantic": {
                "target_mode": "object",
                "agent_center_to_target_footprint_distance_m": 1.25,
                "robot_footprint_distance_m": 1,
            },
        },
    }
    new = deepcopy(original)
    arrival._check_replay(original, new)
    new["metrics"]["semantic"]["agent_center_to_target_footprint_distance_m"] = 1.25001
    with pytest.raises(ValueError, match="center"):
        arrival._check_replay(original, new)
    new = deepcopy(original)
    new["commands"][0]["issued_action3"][0] = 0.02
    with pytest.raises(AssertionError, match="issued_action3"):
        arrival._check_replay(original, new)
    new["commands"][0]["collision_tick"] = 1
    with pytest.raises(ValueError, match="contact"):
        arrival._check_replay(original, new)


def test_opportunity_time_is_the_first_legal_decision():
    items = [arrival.Arrival(False, "turn_limit", 0.25, False, 2, t) for t in (20, 40, 41)]
    items.append(arrival.Arrival(False, "collision", None, False, 0, None))
    stats = arrival._stats(items)
    assert stats["stoppable_by_s"] == {"5": 1, "10": 2, "15": 3, "20": 3, "25": 3}
    assert stats["ever_stoppable"] == stats["missed_stop"] == 3
