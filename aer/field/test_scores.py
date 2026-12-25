"""Check scene grouping, case identity and paired endpoints without a GPU."""

import json
from pathlib import Path

import numpy as np
import pytest

from aer.field import flights, scores


def test_panel() -> None:
    """Changing the viewpoint keeps the original instruction, target mode and label."""
    task = dict(
        scene_id="room",
        episode_id="e1",
        start_xyz=[0, 0, 0],
        instruction="Near the cabinet",
        target_label="cabinet",
        target_mode="near",
    )
    case = dict(
        scene="room",
        episode="e1",
        id="room-e1-new",
        start_xyz=[2, 0, 0],
        start_quat_wxyz=[1, 0, 0, 0],
        instruction="Ignore this",
    )
    benchmark = {"episodes": [task]}
    panel = flights.panel(benchmark, json.dumps([case]).encode())
    selected = panel["tasks"]["room-e1-new"]
    assert selected["instruction"] == task["instruction"] and selected["target_mode"] == "near"
    assert selected["source_episode"] == "e1" and selected["episode_id"] == "room-e1-new"
    assert selected["start_xyz"] == [2, 0, 0] and task["start_xyz"] == [0, 0, 0]
    for bad in ([case, case], [dict(case, id="../bad")], [dict(case, start_xyz=[2, 0.35, 0])]):
        with pytest.raises(ValueError):
            flights.panel(benchmark, json.dumps(bad).encode())


def test_model_binding_and_resume(tmp_path: Path) -> None:
    """Simulator episode seeds and independently trained checkpoint IDs cannot be swapped."""
    info = dict(ok=True, kind="tinyj1", seed=1, checkpoint_sha256="a" * 64)
    bound = flights._binding("tinyj1", info, True)
    target = tmp_path / "config-tinyj1.json"
    flights._publish(target, bound)
    flights._publish(target, bound)
    with pytest.raises(ValueError):
        flights._publish(target, dict(bound, seed=2))
    for name, direct in (("tinyj0", True), ("tinyb1", True), ("tinyj1", False), ("jepa1", True)):
        with pytest.raises(ValueError):
            flights._binding(name, info, direct)
    large = dict(
        info,
        upper="metric_jepa",
        kind="wp-net-1",
        tracker="copy",
        planner="tof",
        carry_waypoint=True,
        shuffle=False,
        text_split="benchmark",
        tof_sha256="b" * 64,
    )
    assert flights._binding("jepa1", large, False)["braking_band"]
    with pytest.raises(ValueError):
        flights._binding("bc1", large, False)


def test_room_bootstrap() -> None:
    """Two starts in A and one in B receive their true weight in every sampled room."""
    tasks = {
        str(i): dict(scene_id=s, target_label="doorway", target_mode="doorway")
        for i, s in enumerate(["A", "A", "B"])
    }
    a, b = np.zeros((2, 6, len(scores.FEATURES)))
    a[[0, 1, 3, 4], 0] = 1
    b[[2, 5], 0] = 1
    b[[0, 1, 3, 4], 1] = 1
    a[:, 2] = a[:, 0] * 0.5
    b[:, 2] = b[:, 0] * 0.5
    report = scores._groups(tasks, [0, 1], 1000, a, b)
    overall = report["overall"]
    assert overall["success_pp"] == pytest.approx(100 / 3)
    assert overall["collision_pp"] == pytest.approx(-200 / 3)
    assert overall["first_only"] == 4 and overall["second_only"] == 2
    assert report["by_scene"]["A"]["n"] == 4 and report["by_seed"]["0"]["n"] == 3
    assert report["ci95"] == {
        "success_pp": [-100, 100],
        "collision_pp": [-100, 0],
        "spl": [-0.5, 0.5],
    }
    assert scores._groups(tasks, [0, 1], 1000, a, a)["ci95"]["success_pp"] == [0, 0]
    assert scores._groups(tasks, [0, 1], 1000, a)["overall"]["successes"] == 4
    with pytest.raises(ValueError):
        scores._groups(tasks, [0, 1], 1000, a, b[:-1])


def test_mixed_services(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the pinned rollout and STOP logic with mocked dynamics, RGB and HTTP."""
    ev = pytest.importorskip("scripts.evaluate_full")
    pytest.importorskip("awm.habitat_extensions.semantic_goal")
    from types import SimpleNamespace

    from scale_nav import clearance, data
    from scale_nav.student_client import StudentClient
    from scale_nav.waypoint_client import WaypointClient
    from scripts import fly_detours

    task = dict(
        scene_id="room",
        episode_id="e1",
        start_xyz=[0, 0, 0],
        goal_xyz=[0, 0, -1],
        cam_forward_m=0.35,
        cam_pitch_deg=1.0,
        cam_height_m=0.35,
        hfov_deg=69.62,
        target_mode="doorway",
        target_label="doorway",
        instruction="Door ahead",
    )
    case = dict(
        scene="room", episode="e1", id="new", start_xyz=[0, 0, 0], start_quat_wxyz=[1, 0, 0, 0]
    )
    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([case]))
    args = SimpleNamespace(
        nav=tmp_path,
        calibration=None,
        output=tmp_path,
        cases=cases,
        standard=False,
        shard=0,
        shards=1,
        policy=["jepa0=1111"],
        direct=["tinyj0=2222"],
    )
    monkeypatch.setattr(data, "load_benchmark", lambda _: {"episodes": [task]})
    contract = {
        "success_condition": {"type": "distance_to_navigation_goal", "max_distance_m": 1.25}
    }
    monkeypatch.setattr(
        fly_detours,
        "prepare",
        lambda _, batch, nav: [dict(batch[0], start_xyz=[0, 0.35, 0], target_contract=contract)],
    )
    monkeypatch.setattr(fly_detours, "path_metrics", lambda *_: {})
    mesh = SimpleNamespace(
        floor_y=0,
        contains=lambda _: True,
        first_collision=lambda _: None,
        snap=lambda p: p,
        distance=lambda p, q: float(np.linalg.norm(p - q)),
    )
    loads = []

    def scene(_root: Path, name: str) -> tuple:
        loads.append(name)
        return SimpleNamespace(rgb=lambda *_: np.zeros((288, 512, 3), np.uint8)), mesh

    monkeypatch.setattr(ev, "load_scene", scene)
    monkeypatch.setattr(
        ev,
        "make_flight",
        lambda: SimpleNamespace(
            reset=lambda p: p, step=lambda _: np.tile([0, 0, 0.35, np.pi / 2], (125, 1))
        ),
    )
    monkeypatch.setattr(
        clearance, "ClearanceSensor", lambda _: SimpleNamespace(sense=lambda _: np.ones((4, 8, 8)))
    )
    info = dict(ok=True, seed=0, kind="tinyj0", checkpoint_sha256="a" * 64)
    wp = dict(
        info,
        upper="metric_jepa",
        tracker="copy",
        planner="tof",
        carry_waypoint=True,
        shuffle=False,
        text_split="benchmark",
        tof_sha256="b" * 64,
    )
    monkeypatch.setattr(ev, "service_health", lambda name, _: info if name == "tinyj0" else wp)
    monkeypatch.setattr(
        StudentClient, "_post", lambda *_: dict(stop_probability=1.0, delta=[0] * 3)
    )
    monkeypatch.setattr(
        WaypointClient,
        "_send",
        lambda *_: dict(stop=1.0, delta=[0] * 3, waypoint=[1, 0], base=[0] * 3),
    )
    flights._run(args)
    flights._run(args)
    assert loads == ["room"]
    report = scores.summarize(tmp_path)
    for family in ("jepa", "tinyj"):
        assert report["policies"][family]["overall"]["successes"] == 1
    direct = tmp_path / "new__tinyj0.json"
    log = json.loads(direct.read_bytes())
    assert "tof_min_m" not in log["commands"][0] and len(log["rgb_sha256"]) == 2
    log["poses"][0][0] = 1
    direct.write_text(json.dumps(log))
    with pytest.raises(ValueError, match="Unpaired"):
        scores.summarize(tmp_path)
    direct.unlink()
    with pytest.raises(FileNotFoundError):
        scores.summarize(tmp_path)

    args.output = tmp_path / "alternative"
    args.policy = []
    args.calibration = tmp_path / "calibration.json"
    args.calibration.write_text(
        json.dumps(dict(threshold=0.25, split="val", sha256={"tinyj0": "a" * 64}))
    )
    flights._run(args)
    with pytest.raises(ValueError, match="Provide"):
        scores.summarize(args.output)
    report = scores.summarize(args.output, calibration=args.calibration)
    assert report["stop_threshold"] == 0.25
    args.calibration.write_text("{}")
    with pytest.raises(ValueError, match="calibration"):
        scores.summarize(args.output, calibration=args.calibration)
