"""Boundary and scorer checks for the offline, fixed-trajectory STOP diagnostic."""

from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.rollout import score
from scripts.image_goal_reach import opportunities, stop_here


def test_first_contact_is_not_a_stop_opportunity():
    def hit(i):
        assert i < 3
        return i == 2

    row = opportunities(3, "collision", hit)
    assert row["last_legal_step"] == 2
    assert row["last_legal_success"]
    assert row["oracle_first_step"] == 2
    contact_only = opportunities(1, "collision", lambda i: i == 1)
    assert not contact_only["any_legal_success"]


def test_timeout_after_last_action_has_no_decision():
    row = opportunities(3, "max_steps", lambda i: i == 3)
    assert row["last_decision_step"] == 2
    assert row["last_legal_step"] == 3
    assert not row["oracle_success"] and not row["decision_only_success"]
    assert row["any_legal_first_step"] == 3
    assert row["last_legal_success"]


def test_reset_and_reentry():
    row = opportunities(0, "model_stop", lambda i: True)
    assert row["oracle_first_step"] == 0
    assert row["oracle_no_start_first_step"] is None
    assert not row["last_legal_no_start_success"]
    row = opportunities(5, "max_steps", lambda i: i in [0, 2, 3])
    assert row["oracle_first_step"] == 0
    assert row["oracle_no_start_first_step"] == 2
    assert not row["last_legal_success"]


def test_immediate_and_after_action_stops():
    for reason in ("model_stop", "model_stop_after_action"):
        row = opportunities(2, reason, lambda i: i == 2)
        assert row["oracle_first_step"] == 2
        assert row["decision_only_success"] == (reason == "model_stop")


@pytest.mark.parametrize("doorway", [False, True])
def test_agrees_with_original_scorer(doorway):
    pytest.importorskip("awm.habitat_extensions.semantic_goal")
    mesh = SimpleNamespace(
        distance=lambda a, b: np.linalg.norm(a - b),
        snap=lambda point: point,
    )
    contract = {"success_condition": {"max_distance_m": 1.25}}
    if doorway:
        contract["success_condition"]["type"] = "distance_to_navigation_goal"
    else:
        contract["semantic_target_footprint_world_xz"] = [[4, -1], [4, 1], [5, 1], [5, -1]]
    task = {
        "goal_xyz": [4, 0.2, 0],
        "target_mode": "doorway" if doorway else "object",
        "target_contract": contract,
        "scan_body_radius_m": 0.25,
        "scan_body_offset_m": 0.18,
    }
    for x in [0.1, 2.4, 2.75, 2.751, 3.6, 4.0]:
        for yaw in (0, np.pi / 2):
            pose = np.array([x, 0, 0.352846, yaw])
            endpoint = {
                "floor_y_m": 0.2,
                "poses": [[0.0, 0, 0.352846, yaw], pose],
                "termination": "model_stop",
                "path_length_m": x,
            }
            assert stop_here(pose, 0.2, task, mesh) == score(task, endpoint, mesh)["success"]


def test_paired_stop_differences_average_seeds_before_scenes():
    from scripts.summarize_image_goal import paired

    keys = [("a", "1"), ("a", "2"), ("b", "3")]

    def arm(active):
        return {
            f"net-{s}": {
                k: {"sr": int(s == 0 and active), "spl": float(s == 0 and active), "hit": 1}
                for k in keys
            }
            for s in range(3)
        }

    stats = paired(arm(False), arm(True), keys, "net")
    assert stats["sr"]["delta"] == pytest.approx(1 / 3)
    np.testing.assert_allclose(stats["sr"]["ci95"], [1 / 3, 1 / 3])
    np.testing.assert_allclose(stats["hit"]["ci95"], [0, 0])


def test_prefix_checks_actions_only_before_either_policy_stops():
    from scripts.summarize_image_goal import compare_predictions

    def actions(x):
        return {"tag": {"episode": {"predictions": np.array(x)}}}

    a = actions([[0, 0, 0], [1, 2, 3]])
    b = actions([[0, 0, 0]])
    assert compare_predictions(a, b) == {"steps": 1, "max_absolute_difference": 0}
    assert compare_predictions(a, actions([[0, 0, 1]]))["max_absolute_difference"] == 1
