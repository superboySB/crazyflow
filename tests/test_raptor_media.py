"""Scoring, sample alignment, invalid telemetry, offline embedding and MuJoCo pose checks."""

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from raptor.media import Trace, load
from raptor.media.camera import Camera
from raptor.media.movie import Layout, segments
from raptor.media.viewer import viewer


@pytest.fixture
def record(tmp_path: Path) -> Trace:
    count = 10
    rpm = np.full((1, 3, count, 4), 900.0)
    mask = np.ones((1, 3, count), dtype=bool)
    mask[0, 0, 4] = False
    target = np.tile([0, 0, 1.0], (count, 1))
    pos = np.tile(target + [0.3, 0, 0.4], (1, 3, 1, 1))
    pos[~mask] = np.nan
    pos[:, :, :2, :] += 500
    cmd = rpm + np.arange(count)[None, None, :, None] * [10, 10, 20, 0]
    cmd[:, :, :2, :] = 0
    cmd[:, :, 5:, :] -= 200
    cmd[~mask] = np.nan
    np.savez(
        tmp_path / "records.npz",
        names=["example"],
        titles=["</script>"],
        methods=["A", "B", "C"],
        rpm_max=1200,
        time=np.arange(count, dtype=np.float32) / 100,
        score=np.arange(count) >= 2,
        target=target,
        pos=pos,
        quat=np.tile([0, 0, 0.6, 0.8], (1, 3, count, 1)),
        rpm=rpm,
        cmd_rpm=cmd,
        tv_acc=np.tile(np.maximum(np.arange(count) - 1, 0) * 0.01, (1, 3, 1)),
        valid=mask,
    )
    return load(tmp_path / "records.npz")[0]


def test_masked_metrics(record: Trace) -> None:
    out = record.metrics()
    assert np.isnan(out[:, :2]).all()
    np.testing.assert_allclose(out[0, 2], [50, 40, 1.0], rtol=1e-6)
    np.testing.assert_allclose(out[0, -1], [50, 40, np.nan], rtol=1e-6)
    np.testing.assert_allclose(out[1, -1], [50, 40, 1.0], rtol=1e-6)
    assert segments(record.valid[0]) == [slice(0, 4), slice(5, 10)]


def test_direction_and_frame_alignment(record: Trace) -> None:
    np.testing.assert_array_equal(record.frames(), [5, 9])
    np.testing.assert_allclose(record.phases()[0, 1] / (2 * np.pi), [0.15, 0.85, 0.15, 0.85])
    record.time[2] += 0.005
    with pytest.raises(ValueError, match="uniform"):
        record.validate()


def test_offline_payload(tmp_path: Path, record: Trace) -> None:
    path = tmp_path / "page.html"
    viewer([record], path)
    content = path.read_text()
    assert "https://" not in content and "http://" not in content
    packed = content.split('id="records">', 1)[1].split("</script>", 1)[0]
    info = json.loads(packed)[0]
    assert info["title"] == "</script>"
    table = np.frombuffer(base64.b64decode(info["traces"][0]), dtype="<f4").reshape(-1, 15)
    assert np.isnan(table[4]).all()
    np.testing.assert_allclose(table[5, :3], record.pos[0, 5])
    np.testing.assert_allclose(np.asarray(info["scores"], float), record.metrics()[:, -1])
    np.testing.assert_allclose(
        np.frombuffer(base64.b64decode(info["tv"][0]), dtype="<f4"), record.tv[0]
    )


def test_camera_pose(record: Trace) -> None:
    camera = Camera()
    try:
        image = Layout(record, [0, 1, 2]).frame(5, camera)
        assert image.size == (1920, 1080)
        np.testing.assert_allclose(camera.data.qpos[:7], [0.3, 0, 1.4, 0.8, 0, 0, 0.6])
        np.testing.assert_allclose(camera.data.qpos[7:], record.phases()[2, 5])
        assert np.asarray(image.crop((32, 193, 640, 497))).std() > 10
    finally:
        camera.close()


def test_terminal_suffix(record: Trace) -> None:
    record.valid[0, 6:] = False
    record.valid[1, 1:] = False
    np.testing.assert_array_equal(record.stops, [6, 1, 10])
    stats = record.metrics()
    assert np.isnan(stats[0, 6:]).all() and np.isnan(stats[1]).all()
    camera = Camera()
    try:
        layout = Layout(record, [0, 1, 2])
        assert layout.start == 0
        assert layout.frame(0, camera).size == (1920, 1080)
        first = layout.frame(6, camera)
        last = layout.frame(9, camera)
        # No synthetic hover, no moving rotors after a terminal sample.
        for left in [32, 656]:
            box = (left, 193, left + 608, 497)
            np.testing.assert_array_equal(np.asarray(first.crop(box)), np.asarray(last.crop(box)))
        assert set(layout.freeze) == {0, 1}
    finally:
        camera.close()


def test_sitl_mapping() -> None:
    from raptor.media.sitl import motor_actions

    motors = np.array([[0.0, 0.5, 0.625, 0.75], [0.875, 0.25, 0.5, 0.0]])
    action = np.array([[-1.0, 0.5, 0.0, 0.25], [0.75, -1.0, -0.5, 0.0]])
    time = np.array([1532, 2118])
    np.testing.assert_array_equal(motor_actions(motors, action, time), action)
    with pytest.raises(ValueError, match="motor order"):
        motor_actions(motors[:, ::-1], action, time)
    with pytest.raises(ValueError, match="timestamps"):
        motor_actions(motors, action, time[::-1])


def test_recorded_rapid_terminations() -> None:
    import csv

    root = Path("release/rapid")
    (h,) = load(root / "traces.npz")
    with (root / "metrics.csv").open() as source:
        rows = list(csv.DictReader(source))
    assert h.methods == [r["method"] for r in rows] == ["RAPTOR", "JAX BPTT", "Lag BPTT"]
    np.testing.assert_allclose(h.stops * h.dt, [float(r["first_missing_sample_s"]) for r in rows])
    for row, stop in zip(rows, h.stops, strict=True):
        assert 0 <= stop * h.dt - float(row["first_failure_s"]) + 1e-8 <= h.dt + 1e-8
    end = h.metrics()[:, -1]
    assert np.isnan(end[:2]).all()
    np.testing.assert_allclose(end[-1, 0], float(rows[-1]["rmse_cm"]), atol=1.0e-5)


def test_published_replay() -> None:
    """The page must contain the released samples and filenames must match the menu."""
    from raptor.media.viewer import payload

    root = Path("release")
    out = root / "videos"
    cases = load(root / "traces.npz")
    page = (out / "replay.html").read_text(encoding="utf-8")
    snapshot = json.loads(page.split('id="records">', 1)[1].split("</script>", 1)[0])
    for data, case in zip(snapshot, cases, strict=True):
        expected = payload(case)
        np.testing.assert_allclose(
            np.asarray(data.pop("scores"), float),
            np.asarray(expected.pop("scores"), float),
            rtol=1e-6,
            equal_nan=True,
        )
        assert data == expected
    assert cases[0].methods[8] == "HF BPTT" and "Rate BPTT" in cases[0].methods
    for name in ("rapid", "sitl", "slow-training", "high-training"):
        assert (out / f"{name}.mp4").stat().st_size > 100_000
