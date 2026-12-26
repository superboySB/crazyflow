"""Offline replay uses recorded images and contact measurements, including partial steps."""

import base64
import io
import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from rgb_yopo import viewer


@pytest.fixture
def recording():
    rng = np.random.default_rng(17)
    # Two complete planning intervals and a final partial interval of 7 physical ticks.
    ticks = np.zeros((38, 18), np.float32)
    ticks[:, 0] = np.arange(38) / 150
    ticks[:, [2, 6, 7, 17]] = 1
    ticks[19, 17] = 0.04
    indices = [0, 15, 30, 37]
    return dict(
        scene="forest",
        mode="rgb",
        result="success",
        camera="splat",
        speed=3.0,
        seed=4,
        time=np.asarray(indices) / 150,
        ticks=ticks[1:],
        state=ticks[indices, :17],
        clearance=ticks[indices, 17],
        goal=[2.0, 0, 1.0],
        boxes=[[1, 1, 1, 0.5, 0.5, 0.5, 0.2, 0.6, 0.2]],
        rgb=rng.integers(0, 256, (4, 48, 80, 3), dtype=np.uint8),
        paths=rng.random((4, 15, 16, 3), dtype=np.float32),
        choice=[5, 3, 7, 8],
        scores=rng.random((4, 15)),
        costs=3 * rng.random((4, 15)),
    )


def test_offline_assets_roundtrip_and_interframe_clearance(recording, tmp_path):
    source = tmp_path / "flight.npz"
    recording["scene"] = "</script><script>test()"
    np.savez_compressed(source, **recording)
    target = tmp_path / "replay.html"
    viewer.build([source], target)
    page = target.read_text()
    assert recording["scene"] not in page
    assert "https://" not in page
    (data,) = json.loads(page.split("const flights=", 1)[1].split(";\n", 1)[0])
    assert data["scene"] == recording["scene"]
    assert data["tick"] == [0, 15, 30, 37]
    assert data["closest"] == 19 and data["nearest"] == 2
    paths = np.frombuffer(base64.b64decode(data["paths"]), dtype="<f4")
    np.testing.assert_array_equal(paths, recording["paths"].ravel())
    sheet = np.asarray(Image.open(io.BytesIO(base64.b64decode(data["rgb"][0]))))
    for i, original in enumerate(recording["rgb"]):
        row, col = divmod(i, data["columns"])
        np.testing.assert_array_equal(
            sheet[row * 48 : (row + 1) * 48, col * 80 : (col + 1) * 80], original
        )


def test_headless_preview_includes_terminal_frame(recording, tmp_path):
    source = tmp_path / "flight.npz"
    np.savez(source, **recording)
    data = viewer.read_flight(source)
    np.testing.assert_array_equal(viewer.samples(data), [0, 1, 2, 3])
    mp4, gif = tmp_path / "clip.mp4", tmp_path / "clip.gif"
    # Run the media CLI in its own process. FFmpeg can then start without
    # forking the multithreaded JAX runtime from the other tests.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rgb_yopo.viewer",
            str(source),
            "--mp4",
            str(mp4),
            "--gif",
            str(gif),
        ],
        check=True,
        close_fds=False,
    )
    with Image.open(gif) as image:
        assert image.n_frames == 4
        assert image.size == (800, 450) and image.info["duration"] == 100
    decode = """
import sys, imageio_ffmpeg
stream = imageio_ffmpeg.read_frames(sys.argv[1])
spec = next(stream)
print(*spec["size"], spec["fps"], sum(1 for _ in stream))
"""
    stats = subprocess.check_output([sys.executable, "-c", decode, str(mp4)], close_fds=False)
    assert tuple(map(float, stats.split())) == (*viewer.SIZE, 10, 4)


@pytest.mark.parametrize("key", ["rgb", "time", "ticks", "choice", "costs"])
def test_reject_corrupt_frames(recording, key, tmp_path):
    if key == "rgb":
        recording[key] = recording[key].astype(np.float32)
    elif key == "time":
        recording[key][1] = 0
    elif key == "choice":
        recording[key][2] = 15
    elif key == "ticks":
        recording[key][14, 0] += 1
    else:
        recording[key][0, 4] = np.nan
    source = tmp_path / "flight.npz"
    np.savez(source, **recording)
    with pytest.raises(ValueError, match=key):
        viewer.read_flight(source)


def test_display_sampling_keeps_critical_proxy_and_original_log(recording, tmp_path):
    n = 2048
    boxes = np.ones((n, 9), dtype=np.float32)
    boxes[:, 0] = np.arange(n) + 5
    boxes[:, 3:6] = 0.01
    boxes[242, :3] = recording["ticks"][18, :3]
    boxes[-1, 3:6] = 3
    recording["boxes"] = boxes
    source = tmp_path / "flight.npz"
    np.savez(source, **recording)
    f = viewer.read_flight(source)
    assert f["boxes_total"] == n and len(f["boxes"]) == 512
    for idx in (242, n - 1):
        assert (f["boxes"] == boxes[idx]).all(axis=1).any()
    np.testing.assert_array_equal(f["boxes"], viewer.read_flight(source)["boxes"])
    np.testing.assert_array_equal(f["trace"][1:, 4], recording["ticks"][:, 17])
    with np.load(source) as raw:
        np.testing.assert_array_equal(raw["boxes"], boxes)
