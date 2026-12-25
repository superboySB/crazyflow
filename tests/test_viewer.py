import base64
from pathlib import Path

import numpy as np
import pytest

from cinema.viewer import build, episode, visibility


def test_camera_axes_and_segment_occlusion() -> None:
    x = np.zeros((7, 17))
    x[:, 2] = 1
    x[:, 6] = 1
    x[3, 5:7] = np.sqrt(0.5)  # +90 deg yaw looks down world +Y.
    x[4, 2] = 4
    x[5, 2] = 4
    # On-axis, behind, before cylinder, yawed, above, through cap, out vertically.
    target = np.array(
        [[2, 0, 1], [-1, 0, 1], [0.5, 0, 1], [0, 2, 1], [2, 0, 4], [2, 0, 2], [2, 0, 3]]
    )
    inside, blocked = visibility(x, target, np.array([[1, 0, 0.2]]))
    np.testing.assert_array_equal(inside, [1, 0, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(blocked, [1, 0, 0, 0, 0, 1, 1])


def _flight(path: Path, valid: list[bool]) -> None:
    x = np.zeros((len(valid), 17), dtype=np.float32)
    x[:, 6] = 1
    x[~np.asarray(valid)] = np.nan
    np.savez(
        path,
        x=x,
        u=np.tile([9.81, 0, 0, 0], (len(x), 1)),
        target=np.tile([1, 0, 0], (len(x), 1)),
        obstacles=np.empty((0, 3)),
        ref=np.zeros((len(x), 3)),
        style="track",
        episode=2,
        dt=0.02,
        seed=15,
        valid=valid,
        label="</script><script>alert(1)</script>",
    )


def test_embed_real_samples_and_escape_metadata(tmp_path: Path) -> None:
    path = tmp_path / "sample.npz"
    _flight(path, [True, True, False])
    result = episode(path)
    assert result["trimmed"]
    raw = np.frombuffer(base64.b64decode(result["frames"]), dtype="<f4").reshape(2, 29)
    np.testing.assert_allclose(raw[:, 17], 9.81)
    np.testing.assert_array_equal(raw[0, 21:], [1, 0, 0, 0, 0, 0, 1, 0])
    dest = tmp_path / "nested" / "flight.html"
    build([path, path], dest)
    html = dest.read_text()
    assert html.count('"frames":') == 2 and "/*__REPLAY__*/" not in html
    assert html.count("</script>") == 1 and "https://" not in html


@pytest.mark.parametrize("valid", [[False], [True, False, True]])
def test_invalid_frame_masks(tmp_path: Path, valid: list[bool]) -> None:
    path = tmp_path / "invalid.npz"
    _flight(path, valid)
    with pytest.raises(ValueError, match="valid"):
        episode(path)


def test_export_respects_clip_and_time(tmp_path: Path) -> None:
    from PIL import Image

    from cinema.preview import Shot, export
    from cinema.viewer import read_flight

    src = tmp_path / "in.npz"
    _flight(src, [True] * 8 + [False] * 4)
    data = read_flight(src)
    shot = Shot(data, 0.04, 0.3)
    assert shot.first == 2 and len(shot.frames) == 6
    out = tmp_path / "preview.gif"
    export([shot], out)
    with Image.open(out) as gif:
        assert gif.size == (720, 405) and gif.n_frames == 2
        assert gif.info["duration"] == 80
        gif.seek(1)
        assert gif.info["duration"] == 40
    with pytest.raises(ValueError, match="valid frame"):
        Shot(data, 1.0, 0.3)
