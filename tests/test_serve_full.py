"""The full-model HTTP bridge must match training preprocessing and isolate requests."""

import json
from http.client import HTTPConnection

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("module")
pytest.importorskip("cka_losses")

from scale_nav.student_client import RGB_SHAPE, StudentClient
from scripts import serve_full as serve


class Vision(torch.nn.Module):
    def forward(self, rgb):
        assert rgb.shape == (1, 3, 288, 512)
        assert rgb.dtype == torch.uint8
        return rgb[:, :, 0, 0].float() / 255


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3))

    def act(self, image, language, prev):
        assert not self.training and not self.bias.requires_grad
        assert torch.is_inference_mode_enabled()
        return 2 * prev + image + self.bias, language[:, 0]


@pytest.fixture
def fixtures(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "FrozenVision", lambda *args: Vision())

    def make_model(variant, seed, kind):
        assert variant == "nav0" and kind == ("bc" if seed else "jepa")
        return Model()

    monkeypatch.setattr(serve, "make_model", make_model)
    (tmp_path / "text").mkdir()
    torch.save(
        {"go": torch.eye(1, 768)[0], "stop": -torch.eye(1, 768)[0]},
        tmp_path / "text" / "simulation-siglip.pt",
    )
    paths = {}
    for i in range(2):
        path = tmp_path / f"{i}.pt"
        torch.save(
            {
                "variant": "nav0",
                "seed": i,
                **({"kind": "bc"} if i else {}),
                "epoch": 2,
                "model": {"bias": torch.full((3,), float(i))},
                "mean": torch.tensor([0.1, 0.01, -0.02]),
                "std": torch.tensor([0.05, 0.02, 0.1]),
                "text_fit": {
                    "center": torch.zeros(768),
                    "directions": (-1 if i else 1) * torch.eye(768),
                },
            },
            path,
        )
        paths[f"nav0-{i}"] = path
    return paths, tmp_path


def test_shared_trunk_preserves_model_specific_heads_and_projections(fixtures):
    paths, root = fixtures
    a, b = serve.load_policies(paths, root, root, "simulation", "cpu", False).values()
    assert a.vision is b.vision and a.model is not b.model
    rgb = np.zeros(RGB_SHAPE, np.uint8)
    rgb[0, 0] = [255, 0, 255]
    prev = np.array([0.12, -0.01, 0.03], dtype=np.float32)
    delta, stop = a.predict(rgb, "go", prev)
    np.testing.assert_allclose(delta, [0.19, -0.03, 0.18], atol=1e-6)
    assert stop == pytest.approx(1 / (1 + np.exp(-1)))
    other, alt = b.predict(rgb, "go", prev)
    np.testing.assert_allclose(other, [0.24, -0.01, 0.28], atol=1e-6)
    assert alt == pytest.approx(1 - stop)
    a.predict(255 - rgb, "stop", np.zeros(3, dtype=np.float32))
    assert a.predict(rgb, "go", prev) == (delta, stop)
    with pytest.raises(ValueError, match="missing"):
        a.predict(rgb, "Go", prev)


def test_service_health_and_physical_zero(fixtures):
    paths, root = fixtures
    policies = serve.load_policies(
        {"test": paths["nav0-0"]}, root, root, "simulation", "cpu", False
    )
    with serve.running(policies, 0) as servers:
        port = servers["test"].server_port
        conn = HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/health")
        info = json.load(conn.getresponse())
        conn.close()
        assert info["kind"] == "test" and info["checkpoint_sha256"] == serve.digest(paths["nav0-0"])
        assert info["binary"] is True
        assert info["text_split"] == "simulation" and info["epoch"] == 2
        client = StudentClient(f"http://127.0.0.1:{port}")
        client.reset("go")
        out = client.act(np.zeros(RGB_SHAPE, np.uint8), np.zeros(3))
        np.testing.assert_allclose(out.delta, [-0.1, -0.01, 0.02], atol=1e-6)
        client.reset("unknown")
        with pytest.raises(RuntimeError, match="HTTP 400"):
            client.act(np.zeros(RGB_SHAPE, np.uint8), np.zeros(3))


def test_policy_order_and_rejected_checkpoints(fixtures):
    assert list(serve.parse_policies(["b=z", "a=y"], 65534)) == ["b", "a"]
    for specs, port in [(["a=z", "a=y"], 1), (["a=z", "b=y"], 65535), (["a"], 8000)]:
        with pytest.raises(ValueError):
            serve.parse_policies(specs, port)
    paths, root = fixtures
    path = paths["nav0-0"]
    ckpt = serve.load_dict(path)
    ckpt["std"][1] = 0
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="statistics"):
        serve.load_policies(paths, root, root, "simulation", "cpu", False)
    with pytest.raises(ValueError, match="projection"):
        serve.text_table({"go": torch.zeros(4096)}, ckpt["text_fit"], "umt5", "cpu")


def test_binary_loopback_matches_json_and_rejects_malformed_data():
    from types import SimpleNamespace

    from scale_nav.student_client import BINARY_HEADER

    requests = []

    def predict(rgb, text, previous):
        requests.append((rgb.copy(), text, previous.copy()))
        return (previous + rgb[0, 0].astype(np.float32) / 255).tolist(), 0.7

    policy = SimpleNamespace(info={"kind": "test"}, predict=predict)
    frame = np.random.default_rng(12).integers(256, size=RGB_SHAPE, dtype=np.uint8)[:, ::-1]
    text = "Go to the 桌子."
    with serve.running({"test": policy}, 0) as servers:
        port = servers["test"].server_port
        client = StudentClient(f"http://127.0.0.1:{port}", stop_confirmations=3)
        assert not client.binary
        outputs = []
        for binary in (False, True):
            client.binary = binary
            client.reset(text)
            a = client.act(frame, [0, 0, 0])
            b = client.act(frame, [0.121234567, -0.008, 0.126])
            outputs.append((a.delta.tolist(), b.delta.tolist(), client.stop_probabilities.copy()))
        assert outputs[0] == outputs[1]
        for i in (0, 1):
            assert requests[i][1] == requests[i + 2][1] == text
            np.testing.assert_array_equal(requests[i][0], frame)
            np.testing.assert_array_equal(requests[i + 2][0], frame)
            np.testing.assert_array_equal(requests[i][2], requests[i + 2][2])
        header = BINARY_HEADER.pack(0, 0, 0, 1)
        rgb = frame.tobytes()
        for bad in (
            b"x",
            header + b"x" + rgb[:-1],
            header + b"x" + rgb + b"x",
            header + b" " + rgb,
            header + b"\xff" + rgb,
            BINARY_HEADER.pack(float("nan"), 0, 0, 1) + b"x" + rgb,
        ):
            with pytest.raises(RuntimeError, match="HTTP 400"):
                client._post(bad)
        assert len(requests) == 4
