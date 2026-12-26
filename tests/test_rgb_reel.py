"""End-to-end tests of paired camera clocks, trace identity and output durations."""

import csv
import json
import subprocess
import sys
from hashlib import sha256

import numpy as np
import pytest
from PIL import Image

from rgb_yopo import reel


@pytest.fixture
def recordings(tmp_path):
    (tmp_path / "protocol.json").write_text(
        json.dumps(dict(ticks_hz=150, radius=0.1, tolerance=0.75))
    )
    start = np.array([0, 0, 1], "f")
    goal = np.array([4, 0, 1], "f")
    boxes = np.array([[2, 0, -0.1, 4, 3, 0.1, 0.2, 0.3, 0.4]], "f")
    layout = sha256(np.concatenate([start, goal, boxes.ravel()]).tobytes()).hexdigest()
    for policy, n in zip(reel.POLICIES | reel.MATTE, (37, 47, 60, 80, 37, 37), strict=True):
        folder = tmp_path / policy
        folder.mkdir()
        ticks = np.zeros((n, 17), "f")
        ticks[:, 0] = np.arange(1, n + 1) * 3.25 / n
        ticks[:, [2, 6]] = 1
        row = dict(
            policy=policy,
            seed=920001,
            blocked=1,
            family="kiosk",
            layout=layout,
            ticks=n,
            trace=sha256(ticks.tobytes()).hexdigest(),
            length_m=3.25,
            clearance_m=0.9,
            efficiency=1,
            result="success",
        )
        with (folder / "episodes.csv").open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=row.keys())
            writer.writeheader()
            writer.writerow(dict(row, seed=920000, blocked=0))
            writer.writerow(row)
        payload = dict(start=start)
        if policy in ("robust", "material_matte", "robust_matte"):
            ids = np.array([0, 15, 30, 37])
            pixels = np.random.default_rng(17).integers(0, 256, (4, 48, 80, 3), dtype=np.uint8)
            if policy == "material_matte":
                pixels[:] = 127
            state = ticks[[0, 14, 29, 36]]
            state[0, :3] = start
            payload = dict(rgb=pixels, time=ids / 150, state=state)
        np.savez_compressed(
            folder / "kiosk-920001.npz", goal=goal, boxes=boxes, ticks=ticks, **payload
        )
    return tmp_path


def test_paired_clock_and_camera_hold(recordings):
    (shot,) = reel.chapters(recordings)
    assert [t.end for t in shot.tracks] == [37, 47, 60, 80]
    assert shot.end == 80
    np.testing.assert_array_equal(reel.timeline(80), [0, 15, 30, 45, 60, 75, 80])
    np.testing.assert_array_equal(reel.timeline(1301)[-4:], [1185, 1200, 1260, 1301])
    x, y, w, h = reel.CAMERA
    for tick, index in [(0, 0), (14, 0), (15, 1), (34, 2), (37, 3), (80, 3)]:
        img = shot.frame(tick)
        assert img.size == reel.SIZE
        np.testing.assert_array_equal(
            np.asarray(img)[y : y + h : 6, x : x + w : 6], shot.frames[index]
        )


def test_matte_uses_material_camera(recordings):
    (shot,) = reel.chapters(recordings, matte=True)
    assert [t.name for t in shot.tracks] == [
        "RGB · materials",
        "RGB · shadows",
        "CrazyRL ToF",
        "Depth YOPO 5m",
    ]
    assert np.all(shot.frames == 127)
    assert shot.tracks[0].color == reel.TEAL


@pytest.mark.parametrize("key,match", [("ticks", "trace"), ("goal", "geometry"), ("time", "clock")])
def test_refuse_misaligned_replays(recordings, key, match):
    path = recordings / "robust/kiosk-920001.npz"
    with np.load(path) as z:
        payload = dict(z)
    payload[key][-1] += 1
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match=match):
        list(reel.chapters(recordings))


def test_paired_reel_media(recordings):
    mp4, gif = recordings / "paired.mp4", recordings / "paired.gif"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "rgb_yopo.reel",
            str(recordings),
            "--mp4",
            str(mp4),
            "--gif",
            str(gif),
        ],
        check=True,
        close_fds=False,
    )
    with Image.open(gif) as image:
        assert image.size == (800, 450) and image.n_frames == 3
        image.seek(2)
        assert image.info["duration"] == 900
    decode = """
import imageio_ffmpeg, sys
stream=imageio_ffmpeg.read_frames(sys.argv[1])
meta=next(stream)
print(*meta["size"], meta["fps"],sum(1 for frame in stream))
"""
    info = subprocess.check_output([sys.executable, "-c", decode, str(mp4)], close_fds=False)
    assert tuple(map(float, info.split())) == (*reel.SIZE, reel.FPS, 26)
