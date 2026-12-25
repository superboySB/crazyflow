"""Check the holdout reel and the single-archive replay interface."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

av = pytest.importorskip("av")
pytest.importorskip("torch")

from aer import holdout, movie  # noqa: E402
from aer.task import HZ  # noqa: E402


def _archive(directory: Path, family: str) -> Path:
    scene, initial, goal, ids = holdout.sample(6, family)
    path = directory / f"jepa-{family}-normal.npz"
    np.savez(
        path,
        scene=scene,
        initial=initial,
        goal=goal,
        instruction=ids,
        command=ids,
        state=np.repeat(initial[:, None, :], 241, axis=1),
        action=np.zeros((6, 240, 4), np.float32),
        stop=np.zeros((6, 240), np.float32),
        length=[1, 2, 1, 1, 240, 3],
        outcome=list("CFFSTS"),
    )
    return path


def test_multi_room_reel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The muxer retains failures, labels every cabinet and follows room-major order."""
    for family in holdout.LAYOUTS:
        _archive(tmp_path, family)
    monkeypatch.setattr(movie, "CAMERA", (48, 32))
    out = tmp_path / "reel.mp4"
    with patch.object(movie, "_text", wraps=movie._text) as draw:
        movie.suite(tmp_path, [0, 1], out, "cpu")
    text = [call.args[3] for call in draw.call_args_list]
    assert [s for s in text if " /   Room " in s] == [
        f"{family.capitalize()}   /   Room {room:03d}"
        for room in (0, 1)
        for family in holdout.LAYOUTS
    ]
    assert {"Collision", "Off target", "Arrived", "A", "B", "C"} <= set(text)
    with av.open(str(out)) as clip:
        stream = clip.streams.video[0]
        assert stream.average_rate == HZ
        assert (stream.width, stream.height) == movie.CANVAS
        # Each segment holds first and last frames for half a second each.
        assert stream.frames == len(holdout.LAYOUTS) * (2 * HZ + 1)


def test_three_obstacles_and_long_timeout(tmp_path: Path) -> None:
    """The final map and both panels support a full 12-second run next to an early stop."""
    path = _archive(tmp_path, "splitter")
    pair = movie._selected(path, [2])[2]
    boxes = movie._cabinets(pair["scene"][0])
    assert len(boxes) == 3 and movie._font(17, "").getlength(movie._legend(boxes)) < 300
    base = movie._layout(pair["scene"][0], 2, 1, 1)
    d = movie.ImageDraw.Draw(base)
    with patch.object(movie, "_text", wraps=movie._text) as draw:
        movie._map(d, pair, 240)
        for lane in range(2):
            movie._panel(d, pair, lane, 240)
    labels = {call.args[3] for call in draw.call_args_list}
    assert {"Timeout", "Arrived", "12.00 s", "0.15 s", "A", "B", "C"} <= labels
    with pytest.raises(ValueError, match="pair IDs"):
        movie.movie(path, [3], tmp_path / "bad.mp4", "cpu")


def test_first_failed_pair(tmp_path: Path) -> None:
    """Keep the pair together when just the second instruction fails."""
    path = tmp_path / "only.npz"
    np.savez(path, outcome=list("SCSSSF"))
    assert movie.failures({"a": path}, 1) == {"a": 2}
    with pytest.raises(ValueError):
        movie.failures({"a": path}, 3)
