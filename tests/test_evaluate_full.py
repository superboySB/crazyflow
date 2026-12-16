"""Exercise the full-policy driver with toy trajectories and no GPU or HTTP server."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("shapely")

from scripts import evaluate_full as ev


def test_benchmark_guards(tmp_path, monkeypatch):
    rows = [{"scene_id": f"s{i % 45:02d}", "episode_id": str(i)} for i in range(157)]
    benchmark = {"episodes": rows}
    monkeypatch.setattr(ev, "load_benchmark", lambda _: benchmark)
    monkeypatch.setattr(ev, "load_episodes", lambda _: [SimpleNamespace(scene_id="s05")])
    args = SimpleNamespace(source=None, data=tmp_path, merge=True, videos=0)
    with pytest.raises(ValueError, match="overlap"):
        ev.tasks_for_run(args)
    monkeypatch.setattr(ev, "load_episodes", lambda _: [])
    with pytest.raises(FileNotFoundError, match="s00.json"):
        ev.tasks_for_run(args)
    for folder, suffix in (("scenes", "gs.ply"), ("labels", "json"), ("navmeshes", "navmesh")):
        (tmp_path / folder).mkdir()
        for i in range(45):
            (tmp_path / folder / f"s{i:02d}.{suffix}").touch()
    monkeypatch.setattr(ev, "available_tasks", lambda b, root: (b["episodes"][:-1], ["missing"]))
    with pytest.raises(ValueError, match="unscorable"):
        ev.tasks_for_run(args)
    monkeypatch.setattr(ev, "available_tasks", lambda b, root: (b["episodes"], []))
    with pytest.raises(ValueError, match="unscorable"):
        ev.tasks_for_run(args)
    benchmark["episodes"] = rows[:-1]
    with pytest.raises(ValueError, match="157"):
        ev.tasks_for_run(args)


def test_sharded_resume_and_merge(tmp_path, monkeypatch):
    tasks = [
        {
            "scene_id": scene,
            "episode_id": str(i),
            "instruction": "go",
            "start_xyz": [0, 0.5, 0],
            "start_quat_wxyz": [1, 0, 0, 0],
            "cam_forward_m": 0.0,
            "hfov_deg": 70.0,
            "cam_pitch_deg": 0.0,
        }
        for i, scene in enumerate(["a", "a", "b", "c"])
    ]
    monkeypatch.setattr(
        ev,
        "tasks_for_run",
        lambda a: (tasks if a.merge else ev.split(tasks, a.shard, a.shards), set()),
    )
    loaded, resets, calls, flights = [], [], [], []

    def scene_loader(root, scene):
        loaded.append(scene)
        camera = SimpleNamespace(rgb=lambda *args: np.zeros((288, 512, 3), np.uint8))
        mesh = SimpleNamespace(floor_y=0.0, contains=lambda _: True, first_collision=lambda _: None)
        return camera, mesh

    class Flight:
        def __init__(self):
            flights.append("dynamics")

        def reset(self, pose):
            self.pose = pose
            resets.append(pose)
            return pose

        def step(self, issued):
            return self.pose[None]

    def post(client, payload):
        assert set(payload) == {"rgb_b64", "instruction", "previous"}
        calls.append(client.port)
        if len(calls) == 3:
            raise RuntimeError("service unavailable")
        return {"delta": [0.1, 0, 0], "stop_probability": 1}

    def score(task, result, mesh):
        assert result["termination"] == "model_stop" and len(result["commands"]) == 1
        success = task["scene_id"] == "b"
        return {"success": success, "spl": float(success), "final_distance_m": 0.25}

    monkeypatch.setattr(ev, "load_scene", scene_loader)
    monkeypatch.setattr(ev, "make_flight", Flight)
    monkeypatch.setattr(ev.StudentClient, "_post", post)
    monkeypatch.setattr(ev, "score", score)
    common = ["--source", "s", "--data", "d", "--output", str(tmp_path), "--shards", "2"]
    run = common + ["--policy", "a=http://127.0.0.1:8600", "--policy", "b=http://127.0.0.1:8601"]
    with pytest.raises(RuntimeError, match="service unavailable"):
        ev.main(run)
    assert len(list((tmp_path / "shard-0/records").glob("*.json"))) == 1
    assert not (tmp_path / "summary.json").exists()
    with pytest.raises(ValueError, match="Resume settings"):
        ev.main(run + ["--max-steps", "99"])
    ev.main(run)
    assert len(calls) == 13 and loaded == ["a", "a", "c"]
    with pytest.raises(FileNotFoundError):
        ev.main(common + ["--merge"])
    ev.main(run + ["--shard", "1"])
    ev.main(run + ["--shard", "1"])
    assert len(calls) == 17 and len(resets) == 9 and loaded == ["a", "a", "c", "b"]
    assert flights == ["dynamics"] * 3
    ev.main(common + ["--merge"])
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["scope"] == "full" and report["episodes"] == 4
    assert all(m["sr"] == m["spl"] == 0.25 for m in report["policies"].values())
    assert len((tmp_path / "episode_results.jsonl").read_text().splitlines()) == 8
    log = tmp_path / "shard-1/episode_results.jsonl"
    first = log.read_text().splitlines()[0] + "\n"
    bad = json.loads(first)
    bad["stop_probabilities"] = [0.1, 1.0]
    log.write_text(json.dumps(bad) + "\n")
    with pytest.raises(ValueError, match="STOP confirmation"):
        ev.main(common + ["--merge"])
    log.write_text(first * 2)
    with pytest.raises(ValueError, match="Duplicate"):
        ev.main(common + ["--merge"])
    log.write_text(first)
    with pytest.raises(ValueError, match="Missing"):
        ev.main(common + ["--merge"])


def test_policy_names_are_unique_and_safe():
    with pytest.raises(ValueError):
        ev.policy_urls(["a=b", "a=c"])
    with pytest.raises(ValueError):
        ev.policy_urls(["../a=b"])
