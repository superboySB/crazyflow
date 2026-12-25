"""Check episode matching, representative-room selection and offline scores."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aer import holdout
from aer.gallery import gallery

if TYPE_CHECKING:
    from pathlib import Path


def _record(layout: str, codes: str) -> dict[str, np.ndarray]:
    scene, initial, goal, ids = holdout.sample(len(codes), layout)
    outcome = np.array(list(codes))
    state = np.repeat(initial[:, None], 5, axis=1)
    state[:, :, 0] += np.arange(5) * 0.05
    return dict(
        scene=scene,
        initial=initial,
        goal=goal,
        instruction=ids,
        command=ids,
        state=state,
        length=np.where(outcome == "T", 4, 2),
        outcome=outcome,
    )


def test_gallery_room_selection_and_scores(tmp_path: Path) -> None:
    """Compare all flights, retain only diagnostic rooms and truncate each trace separately."""
    for name in holdout.LAYOUTS:
        np.savez(tmp_path / f"jepa-{name}-normal.npz", **_record(name, "SSSCSSFT"))
        np.savez(tmp_path / f"bc-{name}-normal.npz", **_record(name, "SSSTSSFC"))
    (tmp_path / "jepa-control-normal.npz").touch()
    (tmp_path / "jepa-gate-stack.npz").touch()
    out = tmp_path / "reports" / "generalization.html"
    gallery(tmp_path, out)
    html = out.read_text(encoding="utf-8")
    assert "https://" not in html and "http://" not in html
    data, _ = json.JSONDecoder().raw_decode(html.split("const {hz,steps,layouts}=")[1])
    assert data["hz"] == 20 and [g["name"] for g in data["layouts"]] == list(holdout.LAYOUTS)
    assert {len(g["rooms"][0]["scene"]) for g in data["layouts"]} == {18, 23, 28}
    for group in data["layouts"]:
        assert group["n"] == 8 and group["limit"] == 4
        assert [room["id"] for room in group["rooms"]] == [0, 1]
        assert group["scores"][0] == {"S": 5, "C": 1, "F": 1, "T": 1, "both": 2}
        jepa, bc = group["rooms"][1]["flights"][1]["tracks"]
        assert jepa["code"] == "C" and len(jepa["xyz"]) == 3
        assert bc["code"] == "T" and len(bc["xyz"]) == 5


def test_gallery_rejects_unmatched_trajectories(tmp_path: Path) -> None:
    """A third cabinet mismatch outside the embedded rooms invalidates the full comparison."""
    run = _record("splitter", "FSSSSS")
    np.savez(tmp_path / "jepa-splitter-normal.npz", **run)
    run["scene"][-2:, 23] += 0.12
    np.savez(tmp_path / "bc-splitter-normal.npz", **run)
    with pytest.raises(ValueError, match="mismatched scene"):
        gallery(tmp_path, tmp_path / "report.html")
