"""Check replay geometry independently of the policy and its sample frequency."""

import json
from pathlib import Path

import numpy as np
import pytest

from aer.audit import _Passages, audit
from aer.data import rollout
from aer.physics import Flight
from aer.task import RADIUS, obstruction, sample


def _rooms() -> np.ndarray:
    room = np.zeros((4, 23), np.float32)
    room[:, :3] = [6, 3, 3]
    room[:, 8:13] = [2, -1, 0.25, 1, 2]
    room[:, 18:] = [4, 1, 0.25, 1, 2]
    return room


def test_order_and_per_flight_clearance() -> None:
    """An intermediate close pass affects just its own minimum. Ignore failures and padding."""
    tracker = _Passages(_rooms())
    trace = np.array(
        [
            [0, 0, 1],
            [1.8, 0.6, 1],
            [2.1, 0.4, 1],
            [3, 0, 0.3],
            [3.8, -0.7, 1],
            [4.1, -0.6, 1],
            [5, 0, 1],
        ],
        dtype=np.float32,
    )
    positions = np.repeat(trace[:, None], 4, axis=1)
    positions[2, 1, 1] = 0.2
    positions[3, 1, 2] = 0.5
    positions[1:6, 2] = trace[[4, 5, 3, 1, 2]]  # Reversing cabinet order is invalid.
    positions[2, 3] = [2, 0, 0]  # Failed flight.
    tracker.update(positions[:4], np.ones(4, bool))
    tracker.update(positions[3:], np.ones(4, bool))
    tracker.update(np.zeros_like(positions), np.zeros(4, bool))
    summary = tracker.summary(np.array([True, True, True, False]))
    assert summary["success_side_pass_by_cabinet"] == [3, 3]
    assert summary["success_side_pass_in_order"] == 2
    assert not summary["all_success_side_pass_in_order"]
    valid = tracker.summary(np.array([True, True, False, False]))
    assert valid["all_success_side_pass_in_order"]
    gap = valid["success_clearance_m"]
    assert gap["walls"]["n"] == gap["cabinets"]["n"] == 2
    assert gap["walls"]["min"] == pytest.approx(0.3 - RADIUS)
    assert gap["walls"]["p50"] == pytest.approx(0.4 - RADIUS)
    assert gap["cabinets"]["min"] == pytest.approx(0.2 - RADIUS)
    assert gap["cabinets"]["p50"] == pytest.approx(0.3 - RADIUS)
    assert gap["by_cabinet"][1]["min"] == pytest.approx(0.6 - RADIUS)


def test_one_cabinet_corner_and_overflight() -> None:
    """A three-dimensional corner miss and an overflight do not prove lateral passage."""
    room = _rooms()[:3, :18]
    room[2, 12] = 0
    tracker = _Passages(room)
    positions = np.array(
        [
            [[0, 0, 1]] * 3,
            [[1.65, 0.1, 2.1], [1.9, -1, 2.5], [1.9, -1, 1]],
            [[1.4, 0.5, 1], [2.1, -1, 2.5], [2.1, -1, 1]],
            [[5, 0, 1]] * 3,
        ],
        dtype=np.float32,
    )
    tracker.update(positions, np.ones(3, bool))
    report = tracker.summary(np.ones(3, bool))
    assert report["success_side_pass_eligible"] == 2
    assert report["success_side_pass_by_cabinet"] == [0]
    gap = report["success_clearance_m"]
    assert gap["walls"]["n"] == 3
    assert gap["cabinets"]["n"] == 2
    assert gap["cabinets"]["min"] == pytest.approx(np.sqrt(0.03) - RADIUS)
    empty = tracker.summary(np.zeros(3, bool))
    assert empty["success_clearance_m"]["cabinets"]["min"] is None
    assert empty["all_success_side_pass_in_order"] is None
    json.dumps(empty, allow_nan=False)


def test_reintegrate_slalom(tmp_path: Path) -> None:
    """Reintegrate a real validation tape, then verify cross-split overlap is rejected."""
    pytest.importorskip("crazyflow", exc_type=ImportError)
    n = 8
    scene, initial, goal, words = sample(n, "validation", layout="slalom")
    flight = Flight(initial)
    try:
        demo = rollout(flight, scene, initial, goal, words, 0, noise=False)
    finally:
        flight.close()
    traj = demo["trajectory"]
    count = traj.shape[1] - 1
    stop = np.zeros((n, count), np.float32)
    stop[:, -10:] = 1
    path = tmp_path / "flight.npz"
    np.savez(
        path,
        scene=scene,
        initial=initial,
        goal=goal,
        instruction=words,
        state=traj[:, :, :12],
        action=traj[:, :-1, 16:20],
        stop=stop,
        length=np.full(n, count),
        outcome=np.full(n, "S"),
        blocked=obstruction(scene, initial, goal),
    )
    meta = dict(
        n=n,
        layout="slalom",
        split="validation",
        sha256="teacher",
        success=n,
        collision=0,
        timeout=0,
        false_stop=0,
    )
    path.with_suffix(".json").write_text(json.dumps(meta))
    np.savez(tmp_path / "validation.npz", scene=scene)
    train = tmp_path / "train-000.npz"
    np.savez(train, scene=sample(n, "train", layout="slalom")[0])
    result = audit(path, tmp_path)
    assert result["trace_hz"] == 500 and result["body_radius_m"] == RADIUS
    assert result["blocked_success_clear_at_side"] == n
    assert result["success_side_pass_by_cabinet"] == [n, n]
    assert result["success_side_pass_in_order"] == n
    assert result["all_success_side_pass_in_order"]
    assert result["success_clearance_m"]["cabinets"]["min"] > 0
    assert result["overlap_train"] == 0 and result["overlap_validation"] == n // 2
    np.savez(train, scene=scene)
    with pytest.raises(ValueError, match="Split overlap"):
        audit(path, tmp_path)
    np.savez(train, scene=scene[:, :18])
    with pytest.raises(ValueError, match="23-column"):
        audit(path, tmp_path)


def test_impact_location() -> None:
    """Differentiate side-wall misses after passing a cabinet from impacts on approach."""
    from aer.audit import _impact

    room, _, goal, _ = sample(6, "validation", layout="slalom")
    xyz = np.zeros((6, 3), np.float32)
    xyz[:, 2] = 1.4
    xyz[:2, 1] = -np.sign(goal[:2, 1]) * room[:2, 1]
    xyz[0, 0] = room[0, 0] - 0.65
    xyz[2, 0] = room[2, 0]
    xyz[3, 2] = 0.0
    xyz[4:, :2] = room[4:, 8:10]
    assert _impact(room, xyz, goal) == dict(
        side_wall=2,
        end_wall=1,
        floor_ceiling=1,
        cabinet=2,
        side_wall_past_last_cabinet=1,
        side_wall_past_last_opposite_goal=1,
    )
