import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from scale_nav.assets import PUBLIC, public_files
from scale_nav.data import (
    Episode,
    audit,
    audit_navmeshes,
    camera_positions,
    load_benchmark,
    load_episodes,
    prepare_task,
    recover_actions,
    verify_file,
)


def quats(yaw):
    c = np.cos(np.array(yaw) / 2)
    s = np.sin(np.array(yaw) / 2)
    return np.column_stack([c, np.zeros_like(c), s, np.zeros_like(c)])


def test_reference_frame_wrap_and_legacy_actions():
    q = quats([0, np.pi / 2, np.pi - 0.1, -np.pi + 0.1])
    p = np.array([[0, 0.4, 0], [1, 0.4, -2], [0, 0.4, -3], [0, 0.4, -3]])
    a = np.array([[2, 1, -np.pi / 2], [1, 1, -np.pi / 2 + 0.1], [0, 0, -0.2]])
    np.testing.assert_allclose(recover_actions(p, q), a, atol=1e-8)
    raw = camera_positions(p, q, 0.35)
    np.testing.assert_allclose(raw[:2], [[0, 0.4, -0.35], [0.65, 0.4, -2]])
    episode = Episode("legacy_rerender/example", "A", "train", "go", raw, q, a, 70, 0.35)
    np.testing.assert_allclose(episode.body_positions, p, atol=1e-8)
    np.testing.assert_allclose(episode.camera_positions, camera_positions(raw, q, 0.35))
    np.testing.assert_array_equal(episode.positions, raw)


def test_task_contract_and_missing_target(tmp_path):
    raw = {
        "scene_id": "A",
        "target_mode": "doorway",
        "start_xyz": [0, 0.2, 1],
        "cam_height_m": 0.35,
    }
    task = prepare_task(raw)
    assert raw["start_xyz"][1] == 0.2
    assert task["start_xyz"][1] == pytest.approx(0.55)
    assert task["target_contract"]["success_condition"]["type"] == "distance_to_navigation_goal"
    with pytest.raises(ValueError, match="already"):
        prepare_task(task)
    raw.update(target_mode="near", target_instance_id="42")
    with pytest.raises(FileNotFoundError):
        prepare_task(raw)
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps(
            [
                {
                    "ins_id": 42,
                    "bounding_box": [
                        {"x": 0, "y": 0},
                        {"x": 0, "y": 1},
                        {"x": 1, "y": 1},
                        {"x": 1, "y": 0},
                    ],
                }
            ]
        )
    )
    obj = prepare_task(raw, labels)
    points = obj["target_contract"]["semantic_target_footprint_world_xz"]
    assert set(map(tuple, points)) == {(0, 0), (0, -1), (1, -1), (1, 0)}
    assert obj["target_mode"] == "object"
    assert obj["scan_body_radius_m"] == 0.25
    assert obj["target_contract"]["success_condition"]["max_distance_m"] == 1.25


def test_verify_tamper(tmp_path):
    obj = tmp_path / "file"
    obj.write_bytes(b"abc")
    record = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    verify_file(obj, record)
    obj.write_bytes(b"xyz")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_file(obj, record)
    obj.write_bytes(b"")
    with pytest.raises(ValueError, match="Size"):
        verify_file(obj, record)


def test_public_coverage():
    config = json.loads(PUBLIC.read_bytes())
    scenes = config["scenes"]
    assert len(scenes) == 38 and sum(v["split"] == "val" for v in scenes.values()) == 1
    for scene, item in scenes.items():
        for key in ("gs.ply", "navmesh"):
            assert item[key]["path"].endswith(f"interior_{scene}.{key}")
            assert len(item[key]["sha256"]) == 64 and item[key]["bytes"] > 0


@pytest.mark.skipif("SCALENAV_ROOT" not in os.environ, reason="Requires pinned ScaleNav checkout")
def test_complete_annotations():
    source = Path(os.environ["SCALENAV_ROOT"])
    smoke = load_episodes(source, split="train", subset="smoke")
    assert len(smoke) == 4 and {ep.scene_id for ep in smoke} == {"0003_839989"}
    assert sorted(len(e.actions) for e in smoke) == [25, 33, 47, 61]
    report = audit(source)
    assert report["simulation"]["train"] == {"episodes": 2460, "scenes": 618, "actions": 95427}
    assert report["simulation"]["val"] == {"episodes": 140, "scenes": 32, "actions": 5474}
    assert max(report["max_abs_error_body_m_m_rad"]) < 2e-4
    assert len(load_benchmark(source, subset="test_subset")["episodes"]) == 16
    spec = load_benchmark(source)
    records = list(public_files(spec))
    assert len({r[2] for r in records}) == len(records) == 38 * 2 + 6 + 45
    public = json.loads(PUBLIC.read_bytes())["scenes"]
    assert set(public).isdisjoint(spec["assets"])
    selected = [e for e in load_episodes(source) if e.scene_id in public]
    assert len(selected) == 280 and all(public[e.scene_id]["split"] == e.split for e in selected)


@pytest.mark.skipif(
    not {"SCALENAV_ROOT", "SCALENAV_NAVMESHES"} <= os.environ.keys(),
    reason="Requires HabitatGS-LN navmeshes",
)
def test_all_test_routes():
    summary = audit_navmeshes(
        load_benchmark(os.environ["SCALENAV_ROOT"]), os.environ["SCALENAV_NAVMESHES"]
    )
    assert summary["verified_scenes"] == 45 and summary["reachable_pairs"] == 157
    assert summary["mean_geodesic_m"] == pytest.approx(3.171188, abs=1e-5)


def test_public_fetch_checks_before_publish(monkeypatch, tmp_path):
    from scale_nav.assets import _fetch

    expected = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
    source = {"repo_id": "fixture/assets", "revision": "0123"}
    record = source, "asset", "scenes/asset", expected
    final = tmp_path / record[2]

    def fake_curl(command, check):
        assert check and command[-1].endswith("fixture/assets/resolve/0123/asset")
        Path(command[-2]).write_bytes(b"bad")

    monkeypatch.setattr("subprocess.run", fake_curl)
    with pytest.raises(ValueError, match="SHA-256"):
        _fetch(record, tmp_path, False)
    assert not final.exists()
    final.with_name("asset.part").write_bytes(b"abc")
    _fetch(record, tmp_path, False)
    _fetch(record, tmp_path, True)
    assert final.read_bytes() == b"abc"


@pytest.mark.skipif("SCALENAV_ROOT" not in os.environ, reason="Requires pinned ScaleNav checkout")
def test_full_assets_plan_offline(tmp_path, monkeypatch):
    from scale_nav import assets

    source = Path(os.environ["SCALENAV_ROOT"])
    spec = load_benchmark(source)
    records = list(public_files(spec, "full"))
    assert len(records) == 45 + 6 + 38
    scene = "0003_839989"
    target = tmp_path / "scenes" / f"{scene}.gs.ply"
    target.parent.mkdir()
    target.write_bytes(b"ply")
    target.with_suffix(".sha256").write_text(hashlib.sha256(target.read_bytes()).hexdigest())
    monkeypatch.setattr(
        "sys.argv",
        [
            "assets",
            "full",
            "--source",
            str(source),
            "--output",
            str(tmp_path),
            "--scene",
            scene,
            "--verify-only",
        ],
    )
    assets.main()
    target.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        assets.main()
