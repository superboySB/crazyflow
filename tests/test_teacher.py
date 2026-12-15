import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from scale_nav.teacher import EVAL_STOP, ScaleNavTeacher, episode_seed


def test_episode_seed_matches_upstream_coffee_machine():
    assert episode_seed("00800-TEEsavR23oF", "traj_2411") == 1065612570


def test_teacher_keeps_raw_delta_and_executes_last_step(monkeypatch):
    frame = np.zeros((288, 512, 3), dtype=np.uint8)
    frame[5, 8] = (7, 0, 241)
    teacher = ScaleNavTeacher()
    calls = []

    def respond(request, timeout):
        payload = json.loads(request.data)
        calls.append(payload)
        if request.full_url.endswith("/reset"):
            response = {
                "ok": True,
                "dt": 0.25,
                "timestep_protocol": 1,
                "next_action_step": 0,
                "overrides_applied": payload["overrides"],
            }
        else:
            step = payload["sample_step"]
            response = {
                "stop": False,
                "confirm_stop": False,
                "action_step": step,
                "dt": 0.25,
                "delta": [0.04, -0.1, 0.3],
                "stop_after_action": step == 1,
            }
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr("scale_nav.teacher.urlopen", respond)
    with pytest.raises(RuntimeError):
        teacher.act(frame)
    teacher.reset("Approach the sofa", seed=21)
    assert calls[0]["overrides"] == {**EVAL_STOP, "eval_seed": 21}
    with pytest.raises(ValueError, match="RGB"):
        teacher.act(frame[:, :128])
    first = teacher.act(frame)
    assert not first.stop and not first.stop_after_action
    image = Image.open(io.BytesIO(base64.b64decode(calls[1]["rgb_b64"])))
    np.testing.assert_array_equal(image, frame)
    last = teacher.act(frame)
    np.testing.assert_allclose(last.delta, [0.04, -0.1, 0.3])
    assert not last.stop and last.stop_after_action
    with pytest.raises(RuntimeError):
        teacher.act(frame)
    teacher.reset("Go to the chair")
    assert not teacher.act(frame).stop_after_action


def test_teacher_rejects_mismatched_dt(monkeypatch):
    def reply(*args, **kwargs):
        return io.BytesIO(b'{"dt": 1}')

    monkeypatch.setattr("scale_nav.teacher.urlopen", reply)
    with pytest.raises(ValueError, match="4 Hz"):
        ScaleNavTeacher().reset("Go to the table")


@pytest.mark.parametrize("stop", [True, "false"])
def test_immediate_stop_or_invalid_flag_ends_history(monkeypatch, stop):
    def respond(request, timeout):
        if request.full_url.endswith("/reset"):
            response = {
                "dt": 0.25,
                "ok": True,
                "next_action_step": 0,
                "timestep_protocol": 1,
                "overrides_applied": EVAL_STOP,
            }
        else:
            response = {
                "dt": 0.25,
                "stop": stop,
                "confirm_stop": False,
                "stop_after_action": True,
                "delta": None,
            }
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr("scale_nav.teacher.urlopen", respond)
    teacher = ScaleNavTeacher()
    teacher.reset("Go to the sofa")
    frame = np.zeros((288, 512, 3), dtype=np.uint8)
    if stop is True:
        decision = teacher.act(frame)
        assert decision.stop and not decision.stop_after_action and decision.delta is None
    else:
        with pytest.raises(ValueError, match="flags"):
            teacher.act(frame)
    with pytest.raises(RuntimeError):
        teacher.act(frame)
