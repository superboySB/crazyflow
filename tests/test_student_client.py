import json
import threading
from http.server import HTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.diagnose import select_episodes
from scale_nav.student_client import RGB_SHAPE, StudentClient
from scripts.serve_student import handler


def test_lossless_transport_stop_and_reset():
    received = []
    probabilities = iter([0.5, 0.5, 0.1, 0.5, 0.9])

    def predict(rgb, instruction, previous):
        received.append((rgb, instruction, previous))
        return [0.12, -0.03, 0.01], next(probabilities)

    rgb = np.random.default_rng(7).integers(0, 256, RGB_SHAPE, dtype=np.uint8)
    issued = [0.045, -0.01, 0.05]
    with HTTPServer(("127.0.0.1", 0), handler("jepa", predict)) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            client = StudentClient(f"http://127.0.0.1:{server.server_port}")
            with pytest.raises(RuntimeError, match="reset"):
                client.act(rgb, np.zeros(3))
            client.reset("first", seed=4)
            with pytest.raises(ValueError, match="physical zero"):
                client.act(rgb, issued)
            first = client.act(rgb, np.zeros(3))
            assert not first.stop
            np.testing.assert_allclose(first.delta, [0.12, -0.03, 0.01])
            client.reset("second", seed=1)
            assert not client.act(rgb, np.zeros(3)).stop
            assert not client.act(rgb, issued).stop
            assert not client.act(rgb, issued).stop
            last = client.act(rgb, issued)
            assert last.stop and last.delta is None and not last.stop_after_action
            assert client.stop_probabilities == [0.5, 0.1, 0.5, 0.9]
            with pytest.raises(RuntimeError, match="reset"):
                client.act(rgb, issued)
            with pytest.raises(RuntimeError, match="HTTP 400"):
                client._post(
                    {"instruction": "bad", "goal": [1, 2], "rgb_b64": "", "previous": issued}
                )
        finally:
            server.shutdown()
            thread.join()
    assert [s for _, s, _ in received] == ["first"] + ["second"] * 4
    np.testing.assert_array_equal(received[0][0], rgb)
    np.testing.assert_allclose(received[-1][2], issued)


def test_no_remote_servers_or_invalid_stop():
    for url in ["https://example.com", "http://192.0.2.1:8630", "http://127.0.0.1:8630/redirect"]:
        with pytest.raises(ValueError):
            StudentClient(url)
    with pytest.raises(ValueError):
        StudentClient(stop_confirmations=0)
    with pytest.raises(ValueError):
        StudentClient(stop_threshold=1.1)


def test_selection_requires_original_split(tmp_path):
    ep = SimpleNamespace(episode_id="key1", scene_id="A", split="val", instruction="go")
    skip = SimpleNamespace(episode_id="key2", scene_id="A", split="val", instruction="go")
    path = tmp_path / "manifest.json"
    row = {"key": "key1", "scene": "A", "split": "val"}
    path.write_text(json.dumps({"episodes": [row]}))
    assert select_episodes([ep, skip], "A", path) == [ep]
    assert select_episodes([ep, skip], "B", path) == []
    row["split"] = "train"
    path.write_text(json.dumps({"episodes": [row]}))
    with pytest.raises(ValueError, match="selection"):
        select_episodes([ep, skip], "A", path)
