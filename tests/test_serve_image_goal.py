"""Offline checks for strictly image-conditioned, hash-addressed policies."""

import hashlib
import json
from http.client import HTTPConnection

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")

from scale_nav.student_client import RGB_SHAPE, StudentClient
from scripts import calibrate_image_stop as cal
from scripts import serve_image_goal as serve


def write_image(folder, name, image):
    path = folder / f"{name}.npy"
    np.save(path, image, allow_pickle=False)
    return {
        "scene": "scene-A",
        "episode": name,
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def manifest(folder, rows):
    path = folder / "manifest.json"
    path.write_text(json.dumps({"rows": rows}))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Vision(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, rgb):
        self.calls += 1
        assert tuple(rgb.shape) == (1, 3, 288, 512) and rgb.dtype == torch.uint8
        return (rgb[:, 0, 0, 0].float() / 255)[:, None, None].expand(-1, 17, 256).half()


class Actor(torch.nn.Module):
    def act(self, current, goal, prev):
        assert not self.training and torch.is_inference_mode_enabled()
        assert current.shape == goal.shape == (1, 17, 256)
        assert current.dtype == goal.dtype == torch.float16
        diff = goal[:, 0, :3].float() - current[:, 0, :3].float()
        return 2 * prev + diff, diff[:, 0]


def test_fixed_goals_and_opaque_wire_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "FrozenVision", lambda *args: Vision())
    monkeypatch.setattr(serve, "make_model", lambda *args: Actor())
    black = np.zeros(RGB_SHAPE, dtype=np.uint8)
    white = 255 - black
    a = write_image(tmp_path, "a", black)
    b = write_image(tmp_path, "b", white)
    # Distinct tasks sharing the same reference image must yield one lookup entry.
    sha = manifest(tmp_path, [a, b, {**a, "episode": "copy"}])
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "variant": "resnet",
            "seed": 0,
            "epoch": 1,
            "model": {},
            "mean": torch.tensor([0.1, 0.01, -0.02]),
            "std": torch.tensor([0.05, 0.02, 0.1]),
        },
        checkpoint,
    )
    policies = serve.load_policies(
        {"p": checkpoint, "q": checkpoint}, tmp_path, tmp_path, "cpu", False
    )
    p, q = policies.values()
    assert p.vision is q.vision and p.vision.calls == 2
    assert p.goals is q.goals and set(p.goals) == {a["sha256"], b["sha256"]}
    assert p.goal.data_ptr() != q.goal.data_ptr()
    with serve.running({"p": p}, 0) as servers:
        port = servers["p"].server_port
        conn = HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/health")
        info = json.load(conn.getresponse())
        conn.close()
        assert info["binary"] and info["text_split"] == "image_goal"
        assert info["visual_stop_sha256"] is None
        assert info["goal_manifest_sha256"] == sha
        assert info["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        client = StudentClient(f"http://127.0.0.1:{port}", stop_threshold=1)
        client.binary = True
        client.reset(b["sha256"])
        one = client.act(black, np.zeros(3))
        np.testing.assert_allclose(one.delta, [-0.05, 0.01, 0.12], atol=1e-6)
        assert client.stop_probabilities[0] == pytest.approx(1 / (1 + np.exp(-1)))
        two = client.act(white, [0.11, 0.01, -0.02])
        np.testing.assert_allclose(two.delta, [0.12, 0.01, -0.02], atol=1e-6)
        client.reset(a["sha256"])
        neutral = client.act(black, np.zeros(3))
        np.testing.assert_allclose(neutral.delta, [-0.1, -0.01, 0.02], atol=1e-6)
        client.reset(b["sha256"])
        np.testing.assert_array_equal(client.act(black, np.zeros(3)).delta, one.delta)
        for bad in ["go to the door", "scene-A", "a", "0" * 64]:
            client.reset(bad)
            with pytest.raises(RuntimeError, match="HTTP 400"):
                client.act(white, np.zeros(3))


def test_bad_manifest_cannot_reach_policy(tmp_path):
    a = write_image(tmp_path, "a", np.zeros(RGB_SHAPE, dtype=np.uint8))
    for rows, reason in [
        ([], "at least one"),
        ([a, a], "duplicate"),
        ([{**a, "file": "../a.npy"}], "relative"),
        ([{**a, "sha256": "0" * 64}], "mismatch"),
        ([{**a, "sha256": "go straight"}], "lowercase"),
        ([write_image(tmp_path, "b", np.zeros(RGB_SHAPE))], "uint8"),
        ([write_image(tmp_path, "c", np.zeros((3, 288, 512), dtype=np.uint8))], "uint8"),
    ]:
        manifest(tmp_path, rows)
        with pytest.raises(ValueError, match=reason):
            serve.read_goals(tmp_path)


def test_score_pairs_and_deterministic_cutoff():
    from types import SimpleNamespace

    token = torch.zeros(2, 17, 2, dtype=torch.float16)
    token[..., 0] = 1
    goal = token[:1].clone()
    token[1, 16, 0] = -1
    # Each token gets one vote, including token 17.
    torch.testing.assert_close(cal.similarity(token, goal), torch.tensor([1.0, 15 / 17]))
    opt = cal.select_threshold([0.875, 0.75, 0.5, 0.125], [1, 0, 1, 0])
    assert opt["threshold"] == 0.875 and opt["tied_optima"] == 2
    assert opt["balanced_accuracy"] == 0.75
    opt = cal.select_threshold([0.875, 0.875, 0.5, 0.125], [1, 0, 1, 0])
    assert opt["threshold"] == 0.5 and opt["candidate_count"] == 3
    assert opt["tp"] == 2 and opt["tn"] == 1
    positions = np.array([[0.75, 7, 0], [0, 1, 0.751], [0, 3, 0]])
    labels = cal.labels(SimpleNamespace(body_positions=positions))
    np.testing.assert_array_equal(labels, [True, False, True])
    with pytest.raises(ValueError, match="both classes"):
        cal.select_threshold([0.1, 0.2], [True, True])


def test_visual_stop_preserves_actions(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "FrozenVision", lambda *args: Vision())
    monkeypatch.setattr(serve, "make_model", lambda *args: Actor())
    white = np.full(RGB_SHAPE, 255, dtype=np.uint8)
    black = np.zeros_like(white)
    a = write_image(tmp_path, "a", white)
    manifest(tmp_path, [a])
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {
            "variant": "resnet",
            "seed": 0,
            "epoch": 1,
            "model": {},
            "mean": torch.tensor([0.1, 0.01, -0.02]),
            "std": torch.tensor([0.05, 0.02, 0.1]),
        },
        checkpoint,
    )
    report = {
        "protocol": cal.PROTOCOL,
        "split": "simulation-val",
        "radius_m": 0.75,
        "stop_rule": "score >= threshold",
        "variants": {k: {"threshold": 1.0 if k == "resnet" else -0.1} for k in serve.WIDTH},
    }
    proximity = tmp_path / "proximity.json"
    proximity.write_text(json.dumps(report))
    args = ({"test": checkpoint}, tmp_path, tmp_path, "cpu", False)
    base = serve.load_policies(*args)["test"]
    visual = serve.load_policies(*args, visual_stop=proximity)["test"]
    with serve.running({"test": visual}, 0) as servers:
        port = servers["test"].server_port
        conn = HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/health")
        info = json.load(conn.getresponse())
        conn.close()
        assert info["visual_stop_sha256"] == hashlib.sha256(proximity.read_bytes()).hexdigest()
        client = StudentClient(f"http://127.0.0.1:{port}", stop_confirmations=3)
        client.binary = True
        key = a["sha256"]
        client.reset(key)
        for frame, prev, prob in [
            (black, np.zeros(3), 0.0),
            (white, np.array([0.1, 0.01, -0.03]), 1.0),
        ]:
            original, original_stop = base.predict(frame, key, prev)
            np.testing.assert_array_equal(client.act(frame, prev).delta, original)
            assert client.stop_probabilities[-1] == prob
            assert 0 < original_stop < 1
    report["variants"]["resnet"]["threshold"] = 2
    proximity.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Invalid visual STOP threshold"):
        serve.visual_thresholds(proximity)
