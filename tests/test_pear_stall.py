"""Only the motion and probability at or before the intervention can affect STOP."""

import numpy as np
import pytest

from aer_pear.control import should_stop
from aer_pear.stall import _effect, first_override


def test_first_matching_prefix():
    record = {
        "turns": [
            {"start": 0, "code": 8, "stop_prob": 0.1},
            {"start": 1, "code": 5, "stop_prob": 0.1},
            {"start": 2, "code": 7, "stop_prob": 0.08},
            {"start": 3, "code": 0, "stop_prob": 0.8},
        ],
        "flight": {"poses": [[0, 0, 1, 0], [0, 0, 1, 0], [0.08, 0.06, 1, 0], [0.09, 0.06, 1, 0]]},
    }
    assert first_override(record, (10, 0.08)) == 2
    for rule in [(0, 0), (9, 0), (10, 0.09)]:
        assert first_override(record, rule) is None
    del record["turns"][-1]
    assert first_override(record, (10, 0.08)) == 2
    assert first_override(record, (10, 0.09)) is None


@pytest.mark.parametrize("move", [0, 8, 9])
def test_no_override_after_reset_or_spin(move):
    assert not should_stop({"flight": {"move": move}}, 1.0, 10, 0)


def test_counts_keep_losses():
    raw = np.array([[0, 0], [0, 0], [1, 0], [1, 0]])
    modified = np.array([[1, 1], [0, 1], [1, 0], [0, 1]])
    assert _effect(modified, raw) == {"successes": 2, "interventions": 3, "gained": 1, "lost": 1}


def test_online_stop_preserves_predictions_and_never_changes_training(monkeypatch):
    from aer_pear import loops
    from aer_pear.report import _turns

    class Straight:
        stop_cm = 10

        def decide(self, *args, **kwargs):
            return [4], [np.eye(10)[4].tolist()], None

    codes = []

    def step(port, path, body):
        item = body["items"][0]
        if "code" in item:
            codes.append(item["code"])
        return [
            {
                "sid": "s",
                "image": "",
                "done": len(codes) == 2,
                "instruction": "go",
                "step": 9 * len(codes),
                "state": {
                    "flight": {"move": 4 if codes else 0},
                    "odometry": {"forward_cm": 6, "right_cm": 8},
                },
            }
        ]

    monkeypatch.setattr(loops, "request", step)
    rows = [{"id": "r", "instruction": "go"}]
    with pytest.raises(ValueError, match="evaluation only"):
        loops.rollout(Straight(), rows, None, 10, record=True)
    _, [turns], _, _ = loops.rollout(Straight(), rows, None, 10)
    assert codes == [4, 0]
    assert turns[-1]["selected"] == 4 and turns[-1]["stop_prob"] == 0
    poses = np.zeros((10, 4))
    poses[-1, :2] = [0.06, 0.08]
    config = {"limit": 10, "batch": 1, "stop_cm": 10}
    _turns(turns, 9, "model_stop", config, poses)
    poses[-1, 0] = 0.07
    with pytest.raises(ValueError, match="greedy"):
        _turns(turns, 9, "model_stop", config, poses)
