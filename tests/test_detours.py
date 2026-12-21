"""Geometric requirements, controlled bypass, and integrity of the paired replay."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import detour_reach
from scripts import summarize_detours as audit


def test_published_panel():
    cases = audit.read(audit.CASES)
    report = audit.read(audit.REPORT)
    assert report["statistics"] == audit.summarize(report, cases)
    audit.verify_clips(report, cases)
    for c in cases:
        g = c["geometry"]
        assert 0.55 <= g["blocked_m"] <= 2.15 and 0.17 <= g["depth_m"] <= 0.6
        assert 0.30 <= g["detour_m"] <= 1.05 and g["direct_m"] < g["shortest_m"] <= 4.95
    report["runs"]["full-jepa"][0] = ["C", 0.5, 0, 0]
    with pytest.raises(ValueError, match="Invalid outcomes"):
        audit.summarize(report, cases)


def test_flight_pair_validity():
    report = audit.read(audit.REPORT)
    p = next((audit.REPORT.parent / "detours").glob("*__short0.json"))
    r = audit.read(p)
    case = next(c for c in audit.read(audit.CASES) if c["id"] != r["episode"])
    with pytest.raises(ValueError, match="manifest"):
        audit.decode(r, case, report["assets"])
    case = next(c for c in audit.read(audit.CASES) if c["id"] == r["episode"])
    r["binding"]["direct"] = True
    with pytest.raises(ValueError, match="policy"):
        audit.decode(r, case, report["assets"])
    r["binding"]["direct"] = False
    r["termination"] = "collision"
    with pytest.raises(ValueError, match="without STOP"):
        audit.decode(r, case, report["assets"])


def test_chord_vs_path():
    sh = pytest.importorskip("shapely", minversion="2")
    from scripts.detour_cases import obstruction
    from scripts.fly_detours import path_metrics

    mesh = SimpleNamespace(area=sh.box(-1, -1, 4, 3) - sh.box(1, 0.5, 2, 1.5))
    obs = obstruction(mesh, [0, 1], [3, 1])
    assert obs == pytest.approx(
        {"direct_m": 3.0, "blocked_m": 1.0, "entry_m": 1.0, "exit_m": 2.0, "depth_m": 0.5}
    )
    assert obstruction(mesh, [0, 0], [3, 0]) is None
    # Crazyflow's second coordinate is -Z in the Habitat frame.
    row = {"poses": [[0, -1], [1, -0.25], [2, -0.25], [3, -1]], "commands": []}
    d = path_metrics(mesh, row)
    assert d["chord_blocked_m"] == pytest.approx(1.0)
    assert d["deviation_m"] == pytest.approx(0.75)


def test_start_and_target_preserved():
    pytest.importorskip("shapely", minversion="2")
    from scale_nav.geometry import habitat_poses
    from scripts.detour_cases import make_start
    from scripts.fly_detours import scenario

    task = {
        "scene_id": "r",
        "episode_id": "e",
        "start_xyz": [2, 0.2, 4],
        "cam_pitch_deg": 0,
        "goal_xyz": [1, 0.2, 1],
        "instruction": "door",
    }
    p = make_start(task, [-1, 3], -0.7)
    episode = scenario(task, dict(scene="r", episode="e", id="new", **p))
    np.testing.assert_allclose(
        habitat_poses(episode["start_xyz"], episode["start_quat_wxyz"]), [-1, -3, 0.2, -0.7]
    )
    assert episode["goal_xyz"] == task["goal_xyz"] and episode["instruction"] == task["instruction"]
    assert task["episode_id"] == "e" and episode["episode_id"] == "new"
    with pytest.raises(ValueError, match="Unmatched"):
        scenario(task, dict(scene="other", episode="e", id="new", **p))


def test_guarded_stop_opportunities():
    report = audit.read(audit.REPORT)
    data = audit.read(detour_reach.PUBLISHED)
    assert data["paired_report_sha256"] == audit.digest(audit.REPORT)
    first = data["first_step"]
    assert detour_reach.statistics(first, report) == data["statistics"]
    i = next(i for i, row in enumerate(report["runs"]["short-jepa"]) if row[0] == "S")
    first["short-jepa"][i] = None
    with pytest.raises(ValueError, match="without legal STOP"):
        detour_reach.statistics(first, report)
