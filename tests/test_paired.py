"""Check seed pairing, exact discordance tests and pooling for native RGB evaluations."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from zuanfeng.paired import report


def _pair(root: Path, seed: int, band: str = "60-65", **changes: object) -> None:
    for name, mode, flags, digest in (
        ("policy", "rate-multi", [1, 1, 1, 0], "a"),
        ("comparison", "attitude-multi", [1, 0, 0, 0], "b"),
    ):
        path = root / str(seed) / f"{name}-{band}"
        path.mkdir(parents=True)
        lo, hi = map(int, band.split("-"))
        data = dict(
            camera="mujoco",
            actor="jax",
            height=0.055,
            domain=1,
            heading_jitter_deg=0,
            blind=False,
            batch=2,
            seed=seed,
            min_roll_deg=lo,
            max_roll_deg=hi,
            control=mode,
            sha256=digest * 64,
            episodes=4,
            success=sum(flags),
            rate=sum(flags) / 4,
        )
        if name == "comparison":
            data.update(changes)
        (path / "metrics.json").write_text(json.dumps(data))
        np.savez(
            path / "episodes.npz",
            roll=np.deg2rad([lo, -hi, hi, -lo]),
            success=np.array(flags, bool),
        )


def test_pool_seeds_not_bands(tmp_path: Path) -> None:
    for band in ("60-65", "65-70"):
        _pair(tmp_path, 112, band)
        _pair(tmp_path, 113, band)
    rows = report(tmp_path, [112, 113], ["60-65", "65-70"])
    assert len(rows) == 6
    row = rows[2]
    assert row["seed"] == "all" and row["n"] == 8
    assert (row["rate_success"], row["att_success"]) == (6, 2)
    assert (row["rate_only"], row["att_only"]) == (4, 0)
    assert row["delta_pp"] == 50 and row["p_exact"] == pytest.approx(0.125)
    assert row["rate_low_pct"] == pytest.approx(40.92754, abs=0.0001)
    with (tmp_path / "paired.csv").open() as f:
        assert list(csv.DictReader(f))[2]["att_sha256"] == "b" * 64


@pytest.mark.parametrize(
    "change",
    [
        {"batch": 1},
        {"sha256": "f" * 64},
        {"episodes": 3},
        {"success": 2},
        {"domain": 2},
        {"min_roll_deg": 55},
    ],
)
def test_reject_unmatched_metadata(tmp_path: Path, change: dict) -> None:
    _pair(tmp_path, 112)
    _pair(tmp_path, 113, **change)
    with pytest.raises(ValueError):
        report(tmp_path, [112, 113], ["60-65"])
    assert not (tmp_path / "paired.csv").exists()


def test_reject_unmatched_rolls_or_repeated_seeds(tmp_path: Path) -> None:
    _pair(tmp_path, 112)
    with pytest.raises(ValueError, match="distinct"):
        report(tmp_path, [112, 112], ["60-65"])
    path = tmp_path / "112/comparison-60-65/episodes.npz"
    np.savez(path, roll=np.deg2rad([65, -60, 65, -60]), success=np.array([1, 0, 0, 0], bool))
    with pytest.raises(ValueError, match="rolls"):
        report(tmp_path, [112], ["60-65"])
