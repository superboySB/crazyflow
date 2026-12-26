"""Reference-free replay, frame geometry and streamed export checks."""

import base64
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from cinema import preview, showcase, viewer


def recording(path: Path, reference=False) -> Path:
    x = np.zeros((15, 17))
    x[:, 2] = 1.2
    x[:, 6] = 1.0
    x[:, 0] = np.arange(len(x)) * 0.02
    x[13:] = np.nan
    meta = {"ref": x[:, :3]} if reference else {"policy": "direct-bptt"}
    np.savez(
        path,
        x=x,
        u=np.tile([9.81, 0.0, 0.0, 0.0], (len(x) - 1, 1)),
        target=x[:, :3] + [2, 0, 0],
        obstacles=[[0, 0, 0], [5, 3, 1]],
        gap=np.linspace(0.25, 0.1, len(x)),
        valid=np.arange(len(x)) < 13,
        dt=0.02,
        style="track",
        seed=4,
        episode=3,
        **meta,
    )
    return path


def test_reference_free_and_mixed_replay(tmp_path):
    direct = recording(tmp_path / "a.npz")
    guided = recording(tmp_path / "b.npz", True)
    record = viewer.episode(direct)
    assert record["policy"] == "direct-bptt"
    assert not record["has_ref"] and record["trimmed"]
    assert record["obstacles"] == [[5, 3, 1]]
    decoded = np.frombuffer(base64.b64decode(record["frames"]), "<f4").reshape(13, 26)
    np.testing.assert_array_equal(decoded[:, -2:], np.tile([1, 0], (13, 1)))
    assert viewer.episode(guided)["has_ref"]
    viewer.build([direct, guided], tmp_path / "both.html")
    html = (tmp_path / "both.html").read_text()
    assert '"has_ref":false' in html and '"has_ref":true' in html
    a, b = showcase.clips([direct, guided], [0.04, 0], [0.08])
    assert a.first == 2 and len(a.frames) == 4 and len(a.reference) == 0
    assert b.first == 0 and len(b.reference) == 4
    # A missing guide must not change the bounding box of a trajectory far from the origin.
    np.testing.assert_allclose(a.scale, b.scale)


def test_cylinder_culling_preserves_pixels(tmp_path, monkeypatch):
    row = viewer.read_flight(recording(tmp_path / "a.npz"))["frames"][0]
    pillars = [[5, 2, 1], [3, -2, 1], [-2, 0, 0.5], [0, 3, 0.4]]
    rots = Rotation.from_euler("xyz", [[0, 0, 0], [1.2, 0.1, 0.5], [0.4, 0.2, 3.1]]).as_matrix()
    images = [preview.camera(row, rot, pillars, (146, 96)) for rot in rots]
    monkeypatch.setattr(preview, "_bounds", lambda *args: (slice(None), slice(None)))
    for image, rot in zip(images, rots):
        full = preview.camera(row, rot, pillars, (146, 96))
        np.testing.assert_array_equal(np.asarray(image), np.asarray(full))


def test_streamed_duration_and_reproducibility(tmp_path):
    src = [recording(tmp_path / "a.npz"), recording(tmp_path / "b.npz", True)]
    gif, mp4 = tmp_path / "preview.gif", tmp_path / "preview.mp4"
    showcase.render(src, start=[0.04, 0.08], seconds=[0.12, 0.5], gif=gif, mp4=mp4)
    with Image.open(gif) as animation:
        assert animation.size == (608, 342)
        assert animation.n_frames == 4
        for i, duration in enumerate([80, 40, 80, 80]):
            animation.seek(i)
            assert animation.info["duration"] == duration
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(mp4))
    assert frames == 7 and seconds == pytest.approx(0.28)
    expected = gif.read_bytes()
    showcase.render(src, start=[0.04, 0.08], seconds=[0.12, 0.5], gif=gif)
    assert gif.read_bytes() == expected


def test_invalid_cut_preserves_previous_result(tmp_path):
    src = recording(tmp_path / "a.npz")
    dest = tmp_path / "preview.gif"
    dest.write_bytes(b"previous export")
    with pytest.raises(ValueError, match="valid frame"):
        showcase.render([src, src], start=[0, 1], gif=dest)
    assert dest.read_bytes() == b"previous export"
    with pytest.raises(ValueError, match="one per recording"):
        showcase.render([src], seconds=[0.04, 0.2], gif=dest)
