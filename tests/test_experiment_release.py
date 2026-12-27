"""Keep training records and the selected deployment file mutually consistent."""

import csv
import json
from pathlib import Path

import numpy as np

from experiment.observer import load


def test_training_records():
    root = Path("release")
    with (root / "holdout.csv").open() as f:
        fitted = [r for r in csv.DictReader(f) if r["name"].startswith("fit-")]
    assert len(fitted) == 15
    name = min(fitted, key=lambda r: float(r["valid_score"]))["name"]
    assert name == (root / "selected.txt").read_text().strip()
    assert (root / name / "observer.npz").read_bytes() == (root / "selected.npz").read_bytes()
    for record in fitted:
        folder = root / record["name"]
        config = json.loads((folder / "config.json").read_text())
        assert config["horizon"] == 112
        assert config["steps"] * config["envs"] in (33554432, 67108864)
        assert all(np.isfinite(w).all() for w in load(folder / "observer.npz"))
        scores = [json.loads(row) for row in (folder / "scores.jsonl").read_text().splitlines()]
        assert scores[-1]["step"] == config["steps"]
        assert list(folder.glob("events.out.tfevents.*"))


def test_impulse():
    records = json.loads(Path("release/impulse.json").read_text())
    assert len(records) == 3
    assert all(
        r["simulator"] == "3.3.2" and r["max_n"] < 0.008 and r["samples"] == 256 for r in records
    )


def test_attempts_and_movies():
    root = Path("release")
    with (root / "pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    index = {(r["policy"], int(r["seed"]), r["task"], r["controller"]): r for r in rows}
    assert len(index) == len(rows) == 42
    for (policy, seed, task, mode), record in index.items():
        assert (policy, seed, task, "official") in index
        assert (policy, seed, task, "learned") in index
        assert (policy, seed, task, "fixed") in index
        n = int(record["attempts"])
        assert 1 <= n <= 64 and 0 <= int(record["resets_at_zero"]) <= n
        assert (record["success"] == "1") == (record["status"] == "ok")
        assert (record["first"] == "1") == (n == 1 and record["status"] == "ok")
        if record["status"] == "exhausted":
            assert n == 64 and not record["pre_rmse_mm"]
        else:
            assert np.isfinite(float(record["pre_rmse_mm"]))
    assert len(list((root / "videos").glob("*.mp4"))) == 7
    for path in (root / "videos").glob("*.json"):
        info = json.loads(path.read_text())
        mode = "official" if path.stem == "valve-eadp" else "learned"
        rec = index[("DP" if info["task"] == "peg" else "EADP", 7291, info["task"], mode)]
        assert info["success"] and rec["success"] == "1"
        assert len(info["steps"]) == int(rec["attempts"])
        assert np.isclose(float(rec["seconds"]), info["duration"])
        assert np.isclose(float(rec["pre_rmse_mm"]), 1000 * info["upstream_rmse"])
        assert np.isclose(float(rec["post_norm_mm"]), info["mean_after_action_mm"])
        assert path.with_suffix(".mp4").is_file()
