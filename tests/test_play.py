from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from PIL import Image

from zuanfeng.play import PANEL, Replay, make_model, record, set_gate
from zuanfeng.task import BOX, HEIGHT, WALL_HALF, WIDTH
from zuanfeng.vision import LED_WIDTH


def test_gate_inner_dimensions_after_scene_edit() -> None:
    model = make_model(960, 680)
    data = mj.MjData(model)
    assert model.nmocap == 2
    np.testing.assert_allclose(model.geom("col_box").size, np.asarray(BOX))
    for theta, height in ((0.0, HEIGHT), (0.45, 0.09), (-0.3, 0.041)):
        half = np.array([WIDTH / 2, height / 2])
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
        _policy: dict,
        seed: int,
        *,
        roll: float | None,
        min_roll: float,
        max_roll: float,
        height: float,
        domain: float,
        offset: tuple | None,
    ) -> dict:
        state = np.zeros((5, 17))
        state[:, 0] = [-0.2, -0.12, -0.04, 0.02, 0.1]
        state[:, 6] = 1
        if offset:
            state[0, 1:3] = offset
        rgb = np.zeros((4, 480, 640, 3), dtype=np.uint8)
        rgb[:, :48, :48, 0] = 255
        rgb[:, 48:96, 48:96, 1] = 255
        rgb[:, 96:144, 96:144, 2] = np.arange(4)[:, None, None] * 84
        # Each command lasts six 150 Hz ticks.
        ticks = np.linspace(state[:-1], state[1:], 7, axis=1)[:, 1:]
        return dict(
            dt=0.04,
            state=state,
            ticks=ticks.reshape(-1, 17),
            action=np.eye(4),
            roll_pitch=np.zeros((4, 2)),
            event_tick=9,
            margin=0.02,
            ref=state[:, :10],
            rgb=rgb,
            roll=0.2 if roll is None else roll,
            half=np.array([WIDTH / 2, height / 2]),
            success=bool(seed),
            collision=not seed,
            event_frame=2,
        )

    monkeypatch.setattr(evaluate, "replay", flight)
    r = Replay({}, 0, HEIGHT, 1.0)
    r.load()
    return r


def test_interactive_edits_and_timeline(replay: Replay) -> None:
    assert replay.last == replay.crossing == 9  # hide poses after the contact
    replay.seek(10)
    assert replay.frame == 9 and replay.paused and replay.decision == 1
    replay.edit("A")
    assert replay.frame == 0 and not replay.paused
    assert replay.angle == pytest.approx(0.2 - np.deg2rad(5))
    replay.flight["roll"] = np.deg2rad(88)
    replay.edit("D")
    assert replay.angle == pytest.approx(np.pi / 2)
    replay.edit("S")
    assert replay.height == pytest.approx(HEIGHT - 0.001)
    replay.height = 0.041
    replay.edit("S")
    assert replay.height == 0.041
    replay.height = 0.09
    replay.edit("W")
    assert replay.height == 0.09
    replay.edit("J")
    replay.edit("I")
    assert replay.offset == pytest.approx((0.05, 0.05))
    replay.edit("R")
    assert replay.seed == 1 and replay.angle is None and replay.offset is None
    assert replay.crossing == 16 and replay.last == 24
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
    np.testing.assert_array_equal(image[111, start + 10], [255, 0, 0])
    np.testing.assert_array_equal(image[133, start + 32], [0, 255, 0])
    np.testing.assert_array_equal(image[155, start + 54], [0, 0, 168])
    assert (image[:600, :600, 1] > 210).sum() > 100

    record(replay, 960, 680, "fpv", output, 1)
    fpv = np.asarray(Image.open(output))
    # The enlarged view has no diagnostic paths or third-person floor.
    np.testing.assert_array_equal(fpv[78:558, :640], replay.rgb)


@pytest.mark.render
def test_videos_share_clock_and_archive_native_rgb(replay: Replay, tmp_path: Path) -> None:
    import imageio.v2 as iio

    output = tmp_path / "demo.mp4"
    record(replay, 960, 680, "follow", output, 2)
    with Image.open(tmp_path / "demo.gif") as gif:
        assert gif.width == 800 and gif.n_frames > 1
    with np.load(tmp_path / "demo-rgb.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["seed"], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(data["decision"], [0, 1, 0, 1, 2, 3])
        np.testing.assert_allclose(data["time_s"], data["decision"] * 0.04)
        np.testing.assert_array_equal(data["roll_pitch"], np.zeros((6, 2)))
        np.testing.assert_array_equal(data["action"], np.eye(4)[data["decision"]])
        rgb, indices = data["rgb"], data["video_to_rgb"]
        assert rgb.shape == (6, 480, 640, 3) and rgb.dtype == np.uint8
        np.testing.assert_array_equal(rgb, replay.flight["rgb"][data["decision"]])
        # Repeated slow-motion and end frames map to the corresponding capture.
        assert len(indices) == 3 + 15 + 8 + 15
        np.testing.assert_array_equal(indices[:4], [0, 0, 1, 1])
        np.testing.assert_array_equal(indices[-15:], np.full(15, 5))
        np.testing.assert_array_equal(data["video_tick"][:4], [0, 3, 6, 9])
        assert data["tick_dt"] == pytest.approx(1 / 150)
    with iio.get_reader(output) as gui, iio.get_reader(tmp_path / "demo-rgb.mp4") as fpv:
        assert gui.count_frames() == fpv.count_frames() == len(indices)
        assert gui.get_meta_data()["fps"] == fpv.get_meta_data()["fps"] == 25
        for i, frame in enumerate(fpv):
            assert frame.shape == (480, 640, 3)
            np.testing.assert_allclose(frame[120, 120], rgb[indices[i], 120, 120], atol=6)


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
