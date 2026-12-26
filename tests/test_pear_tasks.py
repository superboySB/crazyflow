"""Geometry regressions and a full CPU audit when /nav/runs/tasks.json is mounted."""

import hashlib
import io
import json
import urllib.request
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely as sh

from aer_pear.assets import LABELS, PLYS, PUBLIC, download, source, verify_labels
from aer_pear.tasks import Object, Room, diagnostics, free_segment, split_rooms, visible
from scale_nav.data import load_benchmark
from scale_nav.geometry import benchmark_camera, habitat_poses
from scale_nav.navmesh import NavMesh


def test_room_split():
    scenes = json.loads(PUBLIC.read_bytes())["scenes"]
    assert LABELS.keys() == PLYS.keys() == scenes.keys()
    splits = split_rooms(scenes)
    assert Counter(splits.values()) == {"train": 30, "val": 4, "novel": 4}
    assert all(splits[k] == "val" for k in scenes if scenes[k]["split"] == "val")
    with pytest.raises(ValueError):
        split_rooms(dict(list(scenes.items())[:-1]))


def test_authorized_download(tmp_path, monkeypatch):
    # No network. Check that authorization is limited to the initial HF request.
    key = tmp_path / "key"
    key.write_text("sample")
    monkeypatch.setenv("HF_TOKEN_PATH", str(key))
    url = "https://huggingface.co/datasets/mock/labels.json"
    path = tmp_path / "labels.json"
    data = b"[]"

    def open_url(req, timeout):
        assert req.full_url == url and timeout > 0
        assert req.unredirected_hdrs["Authorization"] == "Bearer sample"
        assert "Authorization" not in req.headers
        return io.BytesIO(data)

    monkeypatch.setattr(urllib.request, "urlopen", open_url)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download(url, path, {"sha256": "0" * 64}, gated=True)
    assert not path.exists()
    download(url, path, {"sha256": hashlib.sha256(data).hexdigest()}, gated=True)
    assert path.read_bytes() == data


def test_first_exit():
    outer = sh.box(-1, -2, 10, 2)
    # Both endpoints are legal. A 1 cm gap still interrupts a straight path.
    mesh = SimpleNamespace(area=outer.difference(sh.box(1, -1, 1.01, 1)))
    start = np.zeros(2)
    goal = np.array([4.0, 0.0])
    target = sh.box(4.3, -0.5, 4.9, 0.5)
    assert free_segment(mesh, start, goal).length == pytest.approx(1.0)
    ds = diagnostics(mesh, start, goal, 0.0, target)
    assert ds["blocked"] and ds["strict"] and not ds["straight"]
    # An obstruction close to the marker still permits early stopping.
    mesh.area = outer.difference(sh.box(3.2, -1, 3.3, 1))
    ds = diagnostics(mesh, start, goal, 0.0, target)
    assert ds["blocked"] and ds["straight"] and not ds["strict"]
    mesh.area = outer
    assert not diagnostics(mesh, start, goal, np.pi / 2, target)["straight"]


def test_box_projection():
    target = Object("1", "chair", "chair", sh.box(4, -0.3, 4.6, 0.3), np.array([4.3, 0]), 0, 1.25)
    wall = Object("2", "wall", "", sh.box(1, -1, 1.1, 1), np.array([1.05, 0]), 0, 3)
    boxes = [target, wall]
    tree = sh.STRtree([o.polygon for o in boxes])
    assert not visible(target, np.zeros(2), 0, 0.55, boxes, tree)
    wall.high = 0.25
    assert visible(target, np.zeros(2), 0, 0.55, boxes, tree)
    assert not visible(target, np.zeros(2), 1.1, 0.55, boxes, tree)
    assert not visible(target, np.zeros(2), np.pi, 0.55, boxes, tree)


MANIFEST = Path("/nav/runs/tasks.json")


@pytest.mark.skipif(not MANIFEST.is_file(), reason="Generate the navigation tasks to audit them")
def test_generated_tasks():
    """Reproject all annotated targets using the actual ScaleNav optical transform."""
    records = json.loads(MANIFEST.read_bytes())
    assert len({r["id"] for r in records}) == len(records)
    verify_labels(Path("/nav/refs/labels"))
    upstream = load_benchmark(source(Path("/nav")))
    test = [r for r in records if r["split"] == "test"]
    assert len(test) == len(upstream["episodes"]) == 157
    for row, original in zip(test, upstream["episodes"], strict=True):
        assert all(row[k] == v for k, v in original.items())
    splits = split_rooms(json.loads(PUBLIC.read_bytes())["scenes"])
    assert not {r["scene_id"] for r in test} & splits.keys()
    fresh = [r for r in records if r["split"] != "test"]
    assert {r["scene_id"] for r in fresh} == splits.keys()
    pairs = defaultdict(list)
    for scene, group in groupby(fresh, key=lambda r: r["scene_id"]):
        mesh = NavMesh(Path("/nav/data/navmeshes", scene + ".navmesh"))
        room = Room(mesh, Path("/nav/refs/labels", scene + ".json"))
        targets = {o.uid: o for o in room.targets}
        for row in group:
            assert row["split"] == splits[scene]
            target = targets[row["target_instance_id"]]
            assert target.label == row["target_label"]
            assert target.name in row["instruction"] and "visible" not in row["instruction"]
            raw = np.array([row["start_xyz"], row["goal_xyz"]])
            np.testing.assert_array_equal(raw[:, 1], [mesh.floor_y] * 2)
            start, goal = raw[:, [0, 2]]
            assert target.polygon.distance(sh.Point(start)) > 1.25 + 0.25 + 0.18
            assert target.polygon.distance(sh.Point(goal)) < 1.25
            route = mesh.shortest_path(start, goal)
            assert len(route) > 1 and mesh.first_collision(route) is None
            dist = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
            assert dist == pytest.approx(row["geodesic_m"]) and 2 <= dist <= 6
            assert row["blocked"] == bool(mesh.first_collision([start, goal]))
            pose = habitat_poses(row["start_xyz"], row["start_quat_wxyz"])
            pose[2] += row["cam_height_m"]
            eye, axes = benchmark_camera(
                pose, row["cam_pitch_deg"], row["cam_forward_m"], row["start_quat_wxyz"]
            )
            point = np.array(
                [target.center[0], np.clip(eye[1], target.low, target.high), target.center[1]]
            )
            x, y, z = axes.T @ (point - eye)
            width = -z * np.tan(np.radians(row["hfov_deg"] / 2))
            assert abs(x) < width and abs(y) < width * 9 / 16
            assert (x > 0) == (row["bearing_deg"] > 0)
            if row["side_cue"]:
                assert ("on your right" if x > 0 else "on your left") in row["instruction"]
            if row["pair"]:
                assert not row["straight"]
                pairs[row["pair"]].append((row, target))
    assert pairs
    for entries in pairs.values():
        (a, ta), (b, tb) = entries
        for name in (
            "scene_id",
            "start_xyz",
            "start_quat_wxyz",
            "hfov_deg",
            "cam_height_m",
            "cam_forward_m",
            "cam_pitch_deg",
        ):
            assert a[name] == b[name]
        assert a["bearing_deg"] * b["bearing_deg"] < 0
        assert ta.name != tb.name and ta.polygon.distance(tb.polygon) > 2 * (1.25 + 0.25 + 0.18)


@pytest.mark.skipif(
    not MANIFEST.with_name("expert-summary.json").is_file(),
    reason="Collect BC demonstrations first",
)
def test_expert_panel():
    """Check every successful flight, including the last observation before STOP."""
    import base64

    from PIL import Image

    from aer_pear.teacher import choose

    raw = MANIFEST.read_bytes()
    summary = json.loads(MANIFEST.with_name("expert-summary.json").read_bytes())
    assert summary["tasks_sha256"] == hashlib.sha256(raw).hexdigest()
    rows = choose(json.loads(raw), summary["per_room"])
    assert summary["total"] == len(rows)
    assert len({r["scene_id"] for r in rows}) == 30
    folder = MANIFEST.parent / "expert"
    files = {p.stem for p in folder.glob("*.json")}
    assert files == {r["id"] for r in summary["attempts"] if r["success"]}
    assert len(files) == summary["success"]
    counts = Counter()
    first = {}
    for row, flight in zip(rows, summary["attempts"], strict=True):
        assert row["split"] == "train" and flight["id"] == row["id"]
        assert flight["scene"] == row["scene_id"] and 0 < flight["ticks"] <= 100
        assert 1 <= flight["turns"] <= 10
        if not flight["success"]:
            continue
        counts[flight["scene"]] += 1
        demo = json.loads((folder / (flight["id"] + ".json")).read_bytes())
        assert set(demo) == {"observations", "actions", "id"} and demo["id"] == row["id"]
        assert flight["reason"] == "model_stop" and demo["actions"][-1] == 0
        assert 0 not in demo["actions"][:-1] and len(demo["actions"]) == flight["turns"]
        prev = 0
        for step, (obs, action) in enumerate(
            zip(demo["observations"], demo["actions"], strict=True)
        ):
            assert type(action) is int and 0 <= action <= 9
            assert set(obs) == {"image", "state", "instruction"}
            assert set(obs["state"]) == {"flight", "odometry", "clearance_cm"}
            assert obs["instruction"] == row["instruction"] and obs["state"]["flight"] == {
                "move": prev
            }
            image = base64.b64decode(obs["image"], validate=True)
            with Image.open(io.BytesIO(image)) as frame:
                assert frame.format == "JPEG" and frame.size == (512, 288)
                frame.load()
            if step == 0 and row["pair"]:
                assert first.setdefault(row["pair"], image) == image
            prev = action
    assert dict(counts) == summary["coverage"]
