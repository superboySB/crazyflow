"""Exercise the full-policy driver with toy trajectories and no GPU or HTTP server."""

import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("av")
pytest.importorskip("shapely")

from scale_nav.student_client import BINARY_HEADER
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


def write_goals(folder, tasks):
    folder.mkdir()
    goals = {}
    rows = []
    for i, task in enumerate(tasks):
        image = folder / f"{i}.npy"
        np.save(image, np.full((8, 8, 3), i, dtype=np.uint8))
        sha = hashlib.sha256(image.read_bytes()).hexdigest()
        scene, episode = ev.key(task)
        rows.append(
            {
                "scene": scene,
                "episode": episode,
                "file": image.name,
                "sha256": sha,
                "category": "private",
                "pose": [9, 2, 7],
            }
        )
        goals[scene, episode] = sha
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"rows": rows, "version": 1}))
    return manifest, goals


@pytest.mark.parametrize("mode", ["text", "image", "image-binary"])
def test_sharded_resume_and_merge(tmp_path, monkeypatch, mode):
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
    image = mode != "text"
    if image:
        monkeypatch.setattr(ev, "load_benchmark", lambda source: {"episodes": tasks})
        manifest, goals = write_goals(tmp_path / "goals", tasks)
    received = []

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
        if mode == "image-binary":
            _, _, _, length = BINARY_HEADER.unpack_from(payload)
            assert length == 64
            end = BINARY_HEADER.size + length
            received.append(payload[BINARY_HEADER.size : end].decode())
            assert payload[end:] == bytes(288 * 512 * 3)
        else:
            assert set(payload) == {"rgb_b64", "instruction", "previous"}
            received.append(payload["instruction"])
        assert received[-1] in goals.values() if image else received[-1] == "go"
        calls.append(client.port)
        if len(calls) == 3:
            raise RuntimeError("service unavailable")
        return {"delta": [0.1, 0, 0], "stop_probability": 1}

    def score(task, result, mesh):
        assert result["termination"] == "model_stop" and len(result["commands"]) == 1
        assert task["instruction"] == "go"
        assert received[-2:] == [goals[ev.key(task)] if image else "go"] * 2
        success = task["scene_id"] == "b"
        return {"success": success, "spl": float(success), "final_distance_m": 0.25}

    monkeypatch.setattr(ev, "load_scene", scene_loader)
    monkeypatch.setattr(ev, "make_flight", Flight)
    monkeypatch.setattr(ev.StudentClient, "_post", post)
    monkeypatch.setattr(ev, "score", score)
    common = ["--source", "s", "--data", "d", "--output", str(tmp_path), "--shards", "2"]
    text_args = common.copy()
    if image:
        common += ["--image-goals", str(manifest.parent)]
    health = {}
    monkeypatch.setattr(ev, "service_health", lambda *args: health)
    policies = ["--policy", "a=http://127.0.0.1:8600", "--policy", "b=http://127.0.0.1:8601"]
    if mode == "image-binary":
        stop_file = tmp_path / "stop.json"
        stop_file.write_bytes(b'{"threshold":0.5}\n')
        health["visual_stop_sha256"] = hashlib.sha256(stop_file.read_bytes()).hexdigest()
        uncalibrated = common + ["--binary"]
        with pytest.raises(ValueError, match="Visual STOP mismatch"):
            ev.main(uncalibrated + policies)
        common = uncalibrated + ["--visual-stop", str(stop_file)]
    run = common + policies
    with pytest.raises(RuntimeError, match="service unavailable"):
        ev.main(run)
    assert len(list((tmp_path / "shard-0/records").glob("*.json"))) == 1
    assert not (tmp_path / "summary.json").exists()
    with pytest.raises(ValueError, match="Resume settings"):
        ev.main(run + ["--max-steps", "99"])
    if image:
        original = manifest.read_bytes()
        manifest.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="Resume settings"):
            ev.main(run)
        manifest.write_bytes(original)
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
    rows = [
        json.loads(line) for line in (tmp_path / "episode_results.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 8 and all(row["instruction"] == "go" for row in rows)
    if image:
        assert report["protocol"]["text_split"] == "image_goal"
        if mode == "image-binary":
            assert report["protocol"]["visual_stop_sha256"] == health["visual_stop_sha256"]
            with pytest.raises(ValueError, match="Incompatible shard"):
                ev.main(uncalibrated + ["--merge"])
            stop_file.write_bytes(stop_file.read_bytes() + b" ")
            with pytest.raises(ValueError, match="Incompatible shard"):
                ev.main(common + ["--merge"])
            stop_file.write_bytes(stop_file.read_bytes()[:-1])
        assert report["protocol"]["goal_manifest_sha256"] == hashlib.sha256(original).hexdigest()
        assert all(r["goal_sha256"] == goals[r["scene"], r["episode"]] for r in rows)
        with pytest.raises(ValueError, match="Incompatible shard"):
            ev.main(text_args + ["--merge"])
        manifest.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="Incompatible shard"):
            ev.main(common + ["--merge"])
        manifest.write_bytes(original)
    else:
        assert "goal_manifest_sha256" not in report["protocol"]
        assert all("goal_sha256" not in row for row in rows)
    log = tmp_path / "shard-1/episode_results.jsonl"
    first = log.read_text().splitlines()[0] + "\n"
    if image:
        bad = dict(json.loads(first), goal_sha256="0" * 64)
        log.write_text(json.dumps(bad) + "\n")
        with pytest.raises(ValueError, match="Image goal mismatch"):
            ev.main(common + ["--merge"])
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


def test_verify_goal_mapping(tmp_path):
    episodes = [{"scene_id": "a", "episode_id": "1"}]
    folder = tmp_path / "goals"
    manifest, _ = write_goals(folder, episodes)
    row = json.loads(manifest.read_text())["rows"][0]
    for rows, reason in [
        ([], "Missing"),
        ([row, row], "Duplicate"),
        ([dict(row, episode="9")], "unexpected"),
        ([dict(row, file="../outside.npy")], "Invalid"),
        ([dict(row, file=str(folder / "0.npy"))], "Invalid"),
        ([dict(row, file="0.txt")], "Invalid"),
        ([dict(row, sha256="a" * 64)], "SHA-256"),
    ]:
        manifest.write_text(json.dumps({"rows": rows}))
        with pytest.raises(ValueError, match=reason):
            ev.image_goals(folder, episodes)


def test_service_goal_binding(tmp_path, monkeypatch):
    selection = {"variant": "visual", "seed": 2, "epoch": 6, "sha256": "b" * 64}
    name = "visual-2"
    (tmp_path / name).mkdir()
    (tmp_path / name / "selected.json").write_text(json.dumps(selection))
    metadata = {
        "kind": name,
        "variant": "visual",
        "seed": 2,
        "epoch": 6,
        "checkpoint_sha256": "b" * 64,
        "text_split": "benchmark",
        "ok": True,
    }

    class Service:
        def request(self, method, path):
            assert (method, path) == ("GET", "/health")

        def getresponse(self):
            response = io.BytesIO(json.dumps(metadata).encode())
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr(ev, "HTTPConnection", lambda *args, **kwargs: Service())
    client = SimpleNamespace(port=8600)
    assert ev.verify_service(tmp_path, name, client) == selection["sha256"]
    digest = "e" * 64
    with pytest.raises(ValueError, match="Unexpected service"):
        ev.verify_service(tmp_path, name, client, digest)
    metadata.update(text_split="image_goal", goal_manifest_sha256=digest)
    assert ev.verify_service(tmp_path, name, client, digest) == selection["sha256"]
    with pytest.raises(ValueError, match="Unexpected service"):
        ev.verify_service(tmp_path, name, client)
    for key in ("goal_manifest_sha256", "kind", "variant", "checkpoint_sha256", "seed", "epoch"):
        value = metadata.pop(key)
        with pytest.raises(ValueError, match="Unexpected service"):
            ev.verify_service(tmp_path, name, client, digest)
        metadata[key] = value
    metadata["visual_stop_sha256"] = "c" * 64
    for unexpected in [None, "f" * 64]:
        with pytest.raises(ValueError, match="Unexpected service"):
            ev.verify_service(tmp_path, name, client, digest, unexpected)
    assert ev.verify_service(tmp_path, name, client, digest, "c" * 64) == selection["sha256"]


def test_stop_requires_goals(tmp_path):
    with pytest.raises(SystemExit):
        ev.main(
            [
                "--source",
                "s",
                "--data",
                "d",
                "--output",
                str(tmp_path),
                "--policy",
                "a=http://127.0.0.1:8600",
                "--visual-stop",
                "stop.json",
            ]
        )
