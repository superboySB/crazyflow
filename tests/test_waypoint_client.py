"""Check the loopback packet without opening a socket or loading model weights."""

import base64
import io
import json
from uuid import UUID

import numpy as np
import pytest

from scale_nav import waypoint_client as wp

RGB = np.arange(288 * 512 * 3, dtype=np.uint8).reshape(288, 512, 3)
TOF = np.linspace(0, 4, 256, dtype=np.float32).reshape(4, 8, 8)
ZERO = [0.0] * 3
REPLY = {"delta": [0.1, 0.02, 0], "stop": 0.5, "waypoint": [0.8, -0.1], "base": [0.1, 0, 0]}


@pytest.mark.parametrize("planner", ["direct", "tof"])
def test_act_wire_and_session(monkeypatch, planner):
    packets = []

    class HTTP:
        def __init__(self, host, port, timeout):
            assert (host, port) == ("127.0.0.1", 8600)

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/act")
            assert headers["Content-Type"] == "application/octet-stream"
            state = json.loads(base64.b64decode(headers["X-State"], validate=True))
            assert set(state) == {"instruction", "step", "session", "odometry", "previous"}
            packets.append(state)
            assert body[: RGB.nbytes] == RGB.tobytes()
            expected = TOF.astype("<f4").tobytes() if planner == "tof" else b""
            assert body[RGB.nbytes :] == expected

        def getresponse(self):
            response = io.BytesIO(json.dumps(REPLY).encode())
            response.status = 200
            return response

        def close(self):
            pass

    monkeypatch.setattr(wp, "HTTPConnection", HTTP)
    client = wp.WaypointClient("http://localhost:8600", planner)
    tof = TOF if client.use_tof else None
    command = "走到门边"
    for _ in range(2):
        client.reset(command, seed=117)
        first = client.act(RGB, ZERO, odometry=ZERO, tof=tof)
        assert not first.stop
        np.testing.assert_allclose(first.delta, REPLY["delta"])
        second = client.act(RGB, first.delta, odometry=[0.04, 0, -0.1], tof=tof)
        assert second.stop and second.delta is None
        with pytest.raises(RuntimeError, match="reset"):
            client.act(RGB, ZERO, odometry=ZERO, tof=tof)
    assert [x["step"] for x in packets] == [0, 1, 0, 1]
    assert all(x["instruction"] == command for x in packets)
    a, b, c, d = (UUID(x["session"]) for x in packets)
    assert a == b != c == d
    assert packets[1]["previous"] == REPLY["delta"]
    assert packets[1]["odometry"] == [0.04, 0, -0.1]


def test_reject_bad_packets_and_never_retry_stateful_step(monkeypatch):
    with pytest.raises(ValueError):
        wp.WaypointClient("http://example.org:8000", "tof")
    client = wp.WaypointClient("http://127.0.0.1:8000", "tof")
    client.reset("go")
    with pytest.raises(ValueError, match="zero"):
        client.act(RGB, ZERO, odometry=[0, 0.1, 0], tof=TOF)
    for bad in (None, np.zeros((8, 8)), TOF - 2, TOF * np.nan):
        with pytest.raises(ValueError, match="ToF"):
            client.act(RGB, ZERO, odometry=ZERO, tof=bad)
    monkeypatch.setattr(client, "_send", lambda *_: {**REPLY, "waypoint": [0, np.nan]})
    with pytest.raises(ValueError, match="finite"):
        client.act(RGB, ZERO, odometry=ZERO, tof=TOF)
    with pytest.raises(RuntimeError, match="reset"):
        client.act(RGB, ZERO, odometry=ZERO, tof=TOF)
