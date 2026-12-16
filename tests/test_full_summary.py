"""Aggregate only matched tasks and keep all policy repeats paired when resampling."""

import pytest

from scripts.summarize_full import NAMES, aggregate, scene_intervals


def test_resample_whole_scenes_with_paired_seeds():
    def row(y):
        return {"sr": y, "spl": y * 0.5}

    scores = {n: [[row(0), row(0), row(0)]] * 3 for n in NAMES}
    scores["teacher"] = [[row(1)] * 3]
    scores["nav1"] = [[row(1), row(1), row(0)]] * 3
    result = scene_intervals(scores, ["a", "a", "b"], resamples=500)
    assert result["sr"]["nav1 minus nav0"]["delta"] == pytest.approx(2 / 3)
    assert result["sr"]["nav1 minus nav0"]["ci95"] == [0.0, 1.0]
    assert result["sr"]["UMT5 minus SigLIP"]["delta"] == pytest.approx(2 / 9)
    assert result["spl"]["teacher minus nav0"]["ci95"] == [0.5, 0.5]


def test_stop_counts_for_different_policies():
    reasons = ["model_stop_after_action", "model_stop", "collision", "max_steps"]
    rows = [
        {
            "termination": r,
            "steps": 20,
            "sr": int(i == 1),
            "spl": 0.8 if i == 1 else 0,
            "distance": 2.0,
        }
        for i, r in enumerate(reasons)
    ]
    result = aggregate(rows)
    assert result["stops"] == 2 and result["collisions"] == result["timeout"] == 1
    assert result["sr"] == 0.25 and result["spl"] == 0.2
