"""Paired checks for shared scene sampling, controller inputs and the JSON/CSV reports."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from zuanfeng import camera_check as check
from zuanfeng import policy as net

BASE = Path("assets/policies/rgb.npz")


def test_gained_and_lost_count_same_index_separately_per_seed() -> None:
    def trial(seed: int, successes: list[int]) -> dict:
        return dict(seed=seed, episodes=4, mujoco=dict(successful_indices=successes, invalid=0))

    baseline = [trial(10, [1, 2]), trial(11, [0])]
    challenger = [trial(10, [0, 2]), trial(11, [1, 2])]
    result = check._changes(baseline, challenger, "mujoco")
    assert result == {
        "episodes": 8,
        "baseline_success": 3,
        "success": 4,
        "success_pct": 50.0,
        "gained": 3,
        "lost": 2,
        "delta_pp": 12.5,
        "invalid": 0,
    }
    with pytest.raises(ValueError, match="scene banks"):
        check._changes(baseline, challenger[::-1], "mujoco")


def test_suite_reuses_scene_and_rolls_up_json_to_csv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from zuanfeng.task import Scene

    trials = []

    def pair(_params: tuple, _digest: str, scene: Scene, seed: int, _scale: int) -> dict:
        trials.append(scene)
        outcome = dict(successful_indices=[0], invalid=0)
        return dict(seed=seed, episodes=len(scene.initial), analytic=outcome, mujoco=outcome)

    dest = tmp_path / "camera.json"
    monkeypatch.setattr(check, "_pair", pair)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "camera_check",
            "--checkpoint",
            str(BASE),
            "--checkpoint",
            "assets/policies/aug.npz",
            "--seeds",
            "42",
            "43",
            "--suite",
            "--episodes",
            "4",
            "--output",
            str(dest),
        ],
    )
    check.main()
    report = json.loads(dest.read_text())
    with dest.with_suffix(".csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(trials) == len(report["runs"]) == len(rows) == len(report["summary"]) == 16
    assert all(a is b for a, b in zip(trials[::2], trials[1::2], strict=True))
    assert not np.array_equal(trials[0].initial, trials[2].initial)
    for suite, scene in zip(check.SUITES, trials[::4], strict=True):
        # Seed-matched apertures share poses. A larger domain scales OU wind alone here.
        height, domain = check.SUITES[suite]
        np.testing.assert_allclose(scene.half[:, 1], height / 2)
        np.testing.assert_array_equal(scene.initial, trials[0].initial)
        np.testing.assert_allclose(
            scene.disturbances[..., 2:], trials[0].disturbances[..., 2:] * domain, atol=2e-6
        )
    assert all(int(row["episodes"]) == 8 and int(row["success"]) == 2 for row in rows)
    assert all(int(row["gained"]) == int(row["lost"]) == 0 for row in rows)


def test_no_paired_repeat_or_state_policy() -> None:
    with pytest.raises(ValueError, match="distinct seeds"):
        check.compare_many([BASE], [2, 2], 3, 1, check.SUITES)
    with pytest.raises(ValueError, match="RGB policy"):
        check.compare(Path("assets/policies/ppo.npz"), 4, 42, 1)


@pytest.mark.render
def test_actual_mujoco_expanded_history_and_legacy_schema(tmp_path: Path) -> None:
    # A zero extension retains the same decisions but uses a different history shape.
    old = check.compare(BASE, 8, 14387, 1)
    assert set(old) == {
        "sha256",
        "episodes",
        "seed",
        "mujoco_version",
        "resolution",
        "analytic",
        "mujoco",
        "paired",
    }
    assert sum(old["paired"].values()) == 8
    kind, actor = net.load_policy(BASE)
    path = tmp_path / "expanded.npz"
    net.save(path, kind, net.expand_rgb(actor, 10))
    new = check.compare(path, 8, 14387, 1)
    assert old["sha256"] != new["sha256"]
    for camera in ("analytic", "mujoco"):
        assert old[camera] == new[camera]


@pytest.mark.render
def test_recurrent_controller_uses_public_visual_step(tmp_path: Path) -> None:
    import jax

    from zuanfeng import dagger

    path = tmp_path / "gru.npz"
    net.save(path, "rgb", dagger.init(jax.random.key(73), hidden=12))
    report = check.compare_many([path], [91873], 2, 1, {"combined": (0.08, 1.5)})
    assert report["runs"][0]["height"] == 0.08
    assert {r["camera"] for r in report["summary"]} == {"analytic", "mujoco"}
    for row in report["summary"]:
        assert row["episodes"] == 2 and row["invalid"] == 0
        assert row["success"] == row["baseline_success"]
