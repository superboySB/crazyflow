"""CPU-only closed-loop waypoint evaluation across direct, shuffled and ToF policies."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("shapely")

from scale_nav.geometry import advance
from scripts import evaluate_waypoint as wp


def test_waypoint_shards(tmp_path, monkeypatch):
    tasks = [
        {
            "scene_id": scene,
            "episode_id": str(i),
            "instruction": "go to the chair",
            "start_xyz": [3, 1.5, -2],
            "start_quat_wxyz": [1, 0, 0, 0],
            "cam_forward_m": 0.35,
            "hfov_deg": 70.0,
            "cam_pitch_deg": 0.0,
        }
        for i, scene in enumerate(["a", "a", "b"])
    ]
    ev = wp.ev
    monkeypatch.setattr(
        ev,
        "tasks_for_run",
        lambda args: (tasks if args.merge else ev.split(tasks, args.shard, args.shards), set()),
    )
    sensor_instances, poses, requests = [], [], []
    tof = {"wp-tof-0": 8003, "wp-net-0": 8004, "wp-brake-0": 8005}
    ports = {"wp-0": 8001, "wp-shuffle-0": 8002, **tof}
    weights = tmp_path / "tof.pt"
    weights.write_bytes(b"weights")
    tof_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    (tmp_path / "wp-0").mkdir()
    selection = {"sha256": "d" * 64, "seed": 0, "epoch": 3}
    ev.save(tmp_path / "wp-0/selected.json", selection)

    def health(name, client):
        use_tof = name in tof
        assert client.port == ports[name]
        return {
            "kind": name,
            "text_split": "benchmark",
            "planner": "tof" if use_tof else "direct",
            "epoch": 3,
            "seed": 0,
            "checkpoint_sha256": selection["sha256"],
            "tof_sha256": tof_sha if use_tof else None,
        }

    def load_scene(root, scene):
        camera = SimpleNamespace(rgb=lambda *_: np.zeros((288, 512, 3), np.uint8))
        mesh = SimpleNamespace(floor_y=0.8, contains=lambda _: True, first_collision=lambda _: None)
        return camera, mesh

    class Sensor:
        def __init__(self, camera):
            sensor_instances.append(camera)

        def sense(self, world):
            poses.append(world)
            return np.tile(np.arange(1, 5, dtype=np.float32)[:, None, None], (1, 8, 8))

    class Flight:
        def reset(self, pose):
            self.pose = pose
            return pose

        def step(self, issued):
            np.testing.assert_allclose(issued, [0.18, 0, 0])
            return advance(self.pose, [0.08, 0.01, -0.1])[None]

    def send(self, body, state):
        requests.append(state)
        assert len(body) == 288 * 512 * 3 + (1024 if self.port in tof.values() else 0)
        if not state["step"]:
            assert state["previous"] == state["odometry"] == [0, 0, 0]
        else:
            np.testing.assert_allclose(state["previous"], [0.18, 0, 0])
            np.testing.assert_allclose(state["odometry"], [0.08, 0.01, -0.1])
        return {"delta": [0.24, 0, 0], "base": [0.13, 0, 0], "waypoint": [1, 0.2], "stop": 1}

    def score(task, result, mesh):
        assert result["termination"] == "model_stop"
        return {"success": True, "spl": 0.8, "final_distance_m": 0.4}

    monkeypatch.setattr(ev, "service_health", health)
    monkeypatch.setattr(ev, "load_scene", load_scene)
    monkeypatch.setattr(ev, "make_flight", Flight)
    monkeypatch.setattr(ev, "score", score)
    monkeypatch.setattr(wp, "make_sensor", Sensor)
    monkeypatch.setattr(wp.WaypointClient, "_send", send)
    dest = tmp_path / "runs"
    common = [
        "--source",
        "s",
        "--data",
        "d",
        "--output",
        str(dest),
        "--checkpoints",
        str(tmp_path),
        "--shards",
        "2",
        "--tof-checkpoint",
        str(weights),
    ]
    for name, port in tof.items():
        with pytest.raises(ValueError, match="requires --tof-checkpoint"):
            wp.main(common[:-2] + ["--policy", f"{name}=http://127.0.0.1:{port}"])
    run = common.copy()
    for name, port in ports.items():
        run.extend(["--policy", f"{name}=http://127.0.0.1:{port}"])
    wp.main(run)
    wp.main(run)
    assert len(requests) == 4 * len(ports) and len(sensor_instances) == 1
    wp.main(run + ["--shard", "1"])
    assert len(requests) == 6 * len(ports) and len(sensor_instances) == 2
    assert len(poses) == 6 * len(tof)
    np.testing.assert_allclose(poses[0], [3, 2, 1.5, np.pi / 2])
    np.testing.assert_allclose(poses[1], advance(poses[0], [0.08, 0.01, -0.1]))
    monkeypatch.setattr(ev, "service_health", lambda *_: pytest.fail("Merge should work offline"))
    wp.main(common + ["--merge"])
    report = json.loads((dest / "summary.json").read_text())
    assert report["episodes"] == 3 and report["protocol"]["tof_sha256"] == tof_sha
    assert set(report["policies"]) == ports.keys()
    assert all(v["sr"] == 1 for v in report["policies"].values())
    for row in map(json.loads, (dest / "episode_results.jsonl").read_text().splitlines()):
        (command,) = row["commands"]
        assert command["waypoint"] == [1, 0.2] and command["base"] == [0.13, 0, 0]
        if row["policy"] in tof:
            assert command["tof_min_m"] == [1, 2, 3, 4]
        else:
            assert "tof_min_m" not in command
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="ToF checkpoint"):
        wp.main(common + ["--merge"])
    weights.write_bytes(b"weights")
    ev.save(tmp_path / "wp-0/selected.json", {**selection, "epoch": 4})
    with pytest.raises(ValueError, match="Waypoint checkpoint"):
        wp.main(common + ["--merge"])


def test_ensemble_member_identity(tmp_path):
    members = [x * 64 for x in "abc"]
    for idx, h in enumerate(members):
        path = tmp_path / f"wp-{idx}"
        path.mkdir()
        wp.ev.save(path / "selected.json", {"sha256": h, "seed": idx, "epoch": 1})
    name = "wp-net-3"
    sha = hashlib.sha256("".join(members).encode()).hexdigest()
    meta = {
        "kind": name,
        "seed": 3,
        "epoch": 0,
        "text_split": "benchmark",
        "checkpoint_sha256": sha,
        "tof_sha256": "d" * 64,
        "planner": "tof",
        "member_sha256": members,
    }
    config = {
        "waypoint_services": {name: meta},
        "policies": [name],
        "tof_sha256": "d" * 64,
        "checkpoint_sha256": {name: sha},
    }
    args = SimpleNamespace(tof_checkpoint=None, checkpoints=tmp_path)
    wp.check_bindings(args, config)
    members.reverse()
    with pytest.raises(ValueError, match="Invalid ensemble"):
        wp.check_bindings(args, config)


def test_noise_is_paired_and_resets(monkeypatch):
    inputs = []

    def send(self, body, state):
        inputs.append((body[-1024:], state["odometry"]))
        return {
            "delta": [0.0, 0.0, 0.0],
            "stop": 0.0,
            "waypoint": [1.0, 0.0],
            "base": [0.0, 0.0, 0.0],
        }

    monkeypatch.setattr(wp.WaypointClient, "_send", send)
    c = wp.WaypointClient("http://127.0.0.1:8961", "tof")
    c.noise = True
    for seed in (19, 20, 19):
        c.reset("go to the sofa", seed)
        for i in (0, 1):
            c.act(
                np.zeros((288, 512, 3), np.uint8),
                np.zeros(3),
                odometry=[i * 0.1, 0, 0],
                tof=np.ones((4, 8, 8)),
            )
    assert inputs[:2] == inputs[-2:] and inputs[:2] != inputs[2:4]
    assert inputs[0][1] == [0.0, 0.0, 0.0] and inputs[1][1] != [0.1, 0.0, 0.0]


@pytest.mark.parametrize(
    "key", ["approach_stop", "surface_proxy", "braking_band", "range_geometry"]
)
def test_merge_rejects_protocol_change(key):
    with pytest.raises(ValueError):
        wp.check_bindings(
            SimpleNamespace(), {key: "clearance" if key == "range_geometry" else True}
        )
