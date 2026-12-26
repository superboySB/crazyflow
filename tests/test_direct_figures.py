"""Check pooling across seeds and reject accidental duplicate denominators."""

import csv

import numpy as np
import pytest
from PIL import Image

from cinema.direct_figures import COUNTS, plot, summarize


def _data(tmp_path, seed, n, complete, valid, visible, angle):
    rows = [
        dict(
            model=name,
            seed=seed,
            style="track",
            path="ruckig",
            count=count,
            speed=speed,
            stress=1,
            episodes=n,
            complete=complete,
            valid=valid,
            planned=100 * n,
            visible_budget_pct=visible,
            frame_deg=angle,
        )
        for name in ("a", "b")
        for speed in (4, 8)
        for count in COUNTS
    ]
    file = tmp_path / f"{seed}.csv"
    with file.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return file


def test_episode_planned_and_valid_denominators(tmp_path):
    files = [_data(tmp_path, 1, 3, 1, 150, 40, 6), _data(tmp_path, 2, 1, 0, 50, 30, 14)]
    names, cases, nsteps, stress, data = summarize(files, ["b", "a"], 4)
    assert names == ["b", "a"] and cases == {1: 3, 2: 1}
    assert nsteps == 100 and stress == 1
    np.testing.assert_allclose(data, np.tile([25, 37.5, 8, 200], (8, 1)))
    out = tmp_path / "figure.png"
    plot(files, out)
    with Image.open(out) as figure:
        assert figure.format == "PNG" and figure.width > figure.height


def test_reject_duplicates_and_missing_models(tmp_path):
    file = _data(tmp_path, 1, 2, 1, 130, 55, 6.1)
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([file, file], None, 4)
    with pytest.raises(ValueError, match="Missing"):
        summarize([file], ["a", "missing"], 4)
