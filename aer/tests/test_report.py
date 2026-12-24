"""Exercise the standalone comparison and its decision-frame boundaries."""

from __future__ import annotations

import base64
import io
import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aer.report import report
from aer.task import sample

if TYPE_CHECKING:
    from pathlib import Path


def _trace() -> dict[str, np.ndarray]:
    scene, initial, goal, instruction = sample(4, "validation", layout="slalom")
    state = np.repeat(initial[:, None], 4, axis=1)
    state[:, :, 0] += np.array([0, 0.1, 0.3, 0.5])
    return dict(
        scene=scene,
        initial=initial,
        goal=goal,
        instruction=instruction,
        command=instruction % 2 + 14,
        state=state,
        stop=np.full((4, 3), 0.05),
        length=np.array([1, 2, 3, 3]),
        outcome=np.array(list("CFSS")),
    )


def _payload(out: Path) -> dict:
    html = out.read_text(encoding="utf-8")
    assert 'src="http' not in html and 'href="http' not in html
    return json.loads(html.split("const data=")[1].split(";")[0])


def test_report_counts_all_and_replays_only_selected_rooms(tmp_path: Path) -> None:
    """Unselected pairs count toward the scores. Padded post-termination samples do not play."""
    src, other, out = (tmp_path / name for name in ("a.npz", "b.npz", "compare.html"))
    log = _trace()
    np.savez(src, **log)
    log["outcome"][:] = "T"
    np.savez(other, **log)
    report(src, other, src, [0], out)
    data = _payload(out)
    assert data["scores"][0] == dict(success=2, both=1, collision=1)
    assert data["scores"][1]["success"] == 0
    assert data["n"] == 4 and len(data["rooms"]) == 1
    red, blue = data["rooms"][0]["flights"]
    assert red["command"] == "stop by the red door"
    assert not blue["rgb"] and len(blue["stop"]) == 2
    assert len(red["tracks"][0]["xyz"]) == len(red["angles"]) == 2
    log["scene"][2:, 18] += 0.01
    np.savez(other, **log)
    with pytest.raises(ValueError, match="disagree on scene"):
        report(src, src, other, [0], out)
    with pytest.raises(ValueError, match="room IDs"):
        report(src, src, src, [2], out)


def test_report_lossless_decision_frames(tmp_path: Path) -> None:
    """RGB exactly matches the reference camera, without an extra terminal observation."""
    torch = pytest.importorskip("torch")
    image = pytest.importorskip("PIL.Image")
    from aer.render import render

    src, out = tmp_path / "trace.npz", tmp_path / "camera.html"
    log = _trace()
    np.savez(src, **log)
    report(src, src, src, [0], out, camera=True, device="cpu")
    for i, flight in enumerate(_payload(out)["rooms"][0]["flights"]):
        n = log["length"][i]
        rgb = render(
            torch.from_numpy(log["scene"][i]).expand(n, -1), torch.from_numpy(log["state"][i, :n])
        )
        frames = [image.open(io.BytesIO(base64.b64decode(s))) for s in flight["rgb"]]
        np.testing.assert_array_equal(np.stack(frames), rgb.permute(0, 2, 3, 1).numpy())
