from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from PIL import Image

from zuanfeng.play import PANEL, Replay, make_model, record, set_gate
from zuanfeng.task import BOX, WALL_HALF
from zuanfeng.vision import LED_WIDTH


def test_gate_inner_dimensions_after_scene_edit() -> None:
    model = make_model(960, 680)
    data = mj.MjData(model)
    assert model.nmocap == 2
    np.testing.assert_allclose(model.geom("col_box").size, np.asarray(BOX))
    for theta, height in ((0.0, 0.11), (0.45, 0.09), (-0.3, 0.13)):
        half = np.array([0.2, height / 2])
        set_gate(model, data, half, theta)
        mj.mj_forward(model, data)
        c, s = np.cos(theta), np.sin(theta)
        for i in range(4):
            bar = model.geom(f"bar{i}")
            axis = np.array([0, c, s]) if i < 2 else np.array([0, -s, c])
            sign = -1 if i % 2 == 0 else 1
            expected = sign * (half[i // 2] + LED_WIDTH / 2) * axis
            np.testing.assert_allclose(data.geom_xpos[bar.id], expected, atol=1e-7)
            assert bar.size[0] == WALL_HALF
            assert bar.size[1 + i // 2] == LED_WIDTH / 2


@pytest.fixture
def replay(monkeypatch: pytest.MonkeyPatch) -> Replay:
    from zuanfeng import evaluate

    def flight(
        _policy: tuple,
        seed: int,
        *,
        roll: float | None,
        height: float,
        domain: float,
        offset: tuple | None,
    ) -> dict:
        state = np.zeros((5, 17))
        state[:, 0] = [-0.2, -0.12, -0.04, 0.02, 0.1]
        state[:, 6] = 1
        if offset:
            state[0, 1:3] = offset
        rgb = np.zeros((4, 36, 48, 3))
        rgb[:, 0, 0, 0] = 1
        rgb[:, 1, 1, 1] = 1
        rgb[:, 2, 2, 2] = np.arange(4) / 3
        return dict(
            dt=0.04,
            state=state,
            ticks=np.stack(((state[1:] + state[:-1]) / 2, state[1:]), axis=1).reshape(-1, 17),
            event_tick=3,
            margin=0.02,
            ref=state[:, :10],
            rgb=rgb,
            roll=0.2 if roll is None else roll,
            half=np.array([0.2, height / 2]),
            success=bool(seed),
            collision=not seed,
            event_frame=2,
        )

    monkeypatch.setattr(evaluate, "replay", flight)
    r = Replay(("rgb", ()), 0, 0.11, 1.0)
    r.load()
    return r


def test_interactive_edits_and_timeline(replay: Replay) -> None:
    assert replay.last == replay.crossing == 3  # hide poses after the contact
    replay.seek(5)
    assert replay.frame == 3 and replay.paused
    replay.edit("A")
    assert replay.frame == 0 and not replay.paused
    assert replay.angle == pytest.approx(0.2 - np.deg2rad(5))
    replay.edit("S")
    assert replay.height == pytest.approx(0.105)
    replay.edit("J")
    replay.edit("I")
    assert replay.offset == pytest.approx((0.05, 0.05))
    replay.edit("R")
    assert replay.seed == 1 and replay.angle is None and replay.offset is None
    assert replay.crossing == 5 and replay.last == 8
    replay.seek(-15)
    assert replay.frame == 0


@pytest.mark.render
def test_record_actual_rgb_frame(replay: Replay, tmp_path: Path) -> None:
    replay.edit("R")
    output = tmp_path / "gap.png"
    record(replay, 960, 680, "follow", output, 1)
    image = np.asarray(Image.open(output))
    assert image.shape == (680, 960, 3)
    # Check time alignment, channel order and orientation after the OpenGL readback.
    start = 960 - PANEL + 16
    np.testing.assert_array_equal(image[101, start], [255, 0, 0])
    np.testing.assert_array_equal(image[107, start + 6], [0, 255, 0])
    np.testing.assert_array_equal(image[113, start + 12], [0, 0, 170])
    assert (image[:600, :600, 1] > 210).sum() > 100


@pytest.mark.render
def test_glfw_controls(replay: Replay, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    import glfw

    from zuanfeng.play import interactive

    if not os.environ.get("DISPLAY") or os.getenv("MUJOCO_GL") != "glfw":
        pytest.skip("Requires an X display and MUJOCO_GL=glfw")

    callbacks = {}

    def register_key(window: object, callback: object) -> None:
        callbacks.update(window=window, key=callback)

    def register_mouse(window: object, callback: object) -> None:
        callbacks["mouse"] = callback

    def poll() -> None:
        window = callbacks["window"]
        callbacks["mouse"](window, glfw.MOUSE_BUTTON_LEFT, glfw.PRESS, 0)
        for code in (glfw.KEY_C, glfw.KEY_B, glfw.KEY_G, glfw.KEY_LEFT):
            callbacks["key"](window, code, 0, glfw.PRESS, 0)

    monkeypatch.setattr(glfw, "set_key_callback", register_key)
    monkeypatch.setattr(glfw, "set_mouse_button_callback", register_mouse)
    monkeypatch.setattr(glfw, "get_cursor_pos", lambda _: (890, 499))  # Random
    monkeypatch.setattr(glfw, "poll_events", poll)
    interactive(replay, 960, 680, "follow", 1)
    assert replay.paused and replay.box and replay.seed == 1
    assert replay.frame + 1 == replay.crossing
