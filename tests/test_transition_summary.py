"""Regression tests for the matched upper/lower policy experiment."""

import csv
import json

import numpy as np
import pytest

from scripts import summarize_transition as st


def test_transition_loss_and_supervision_only():
    t = {
        k: 1.0
        for k in (
            "waypoint",
            "stop",
            "forward",
            "reg",
            "local",
            "goal",
            "reverse",
            "tangent",
            "coupling",
        )
    }
    st.check_loss("transition_residual", {**t, "consistency": 1.0, "loss": 13.0})
    st.check_loss("transition_jepa", {**t, "loss": 11.0})
    st.check_loss("transition_supervised", {**t, "loss": 5.0})
    st.check_loss("endpoint_jepa", {**t, "start": 1, "endpoint": 1, "loss": 7.55})
    for kind in ("transition_jepa", "transition_supervised"):
        with pytest.raises(ValueError, match="training loss"):
            st.check_loss(kind, {**t, "loss": 10})


def task(reason="model_stop", success=1, reached=1):
    return {
        "termination": reason,
        "sr": success,
        "spl": 0.7 * success,
        "reached": reached,
        "steps": 1,
        "distance": 1,
        "changed": 0,
        "initial": [1.0, 0.0],
        "ref_m": 2,
    }


def test_paired_outcome_denominators():
    a = {"a": task(), "b": task(success=0), "c": task("max_steps", 0, 0)}
    b = {"a": task("collision", 0, 0), "b": task(), "c": task()}
    diff = st.compare([a], [b], list(a), np.array([[2, 0], [0, 2]]), np.array([0, 0, 1]))
    assert diff["reach_rate"]["delta"] == 0
    assert diff["false_stop_rate"]["delta"] == pytest.approx(1 / 3)
    assert diff["timeout_rate"]["delta"] == pytest.approx(1 / 3)
    assert diff["pairs"]["collision_to_success"] == 1
    assert st.metrics(list(a.values()))["missed_stops"] == 1


def test_unmatched_low_level_and_initial_waypoints_fail():
    trials = {name: [{"k": task()} for _ in range(3)] for name in st.UPPER}
    hashes = {n: "a" if n in ("baseline", "original") else "b" for n in st.UPPER}
    st.check_pairing(trials, hashes, ["k"])
    with pytest.raises(ValueError, match="ToF"):
        st.check_pairing(trials, {**hashes, "control": "a"}, ["k"])
    trials["transition"][1]["k"]["initial"] = [0, 0]
    with pytest.raises(AssertionError):
        st.check_pairing(trials, hashes, ["k"])


def test_full_summary_publishes_all_seeds(tmp_path, monkeypatch):
    episodes = [
        {"scene_id": str(i % 45), "episode_id": str(i), "instruction": "go"} for i in range(157)
    ]
    monkeypatch.setattr(st, "load_benchmark", lambda _: {"episodes": episodes})
    choices = {
        k: [{"sha256": "c" * 64, "epoch": 2, "val": {"selection": 1}}] * 3
        for k in st.UPPER.values()
    }
    traces = {
        k: [{"losses": [{"loss": 3}, {"loss": 2}, {"loss": 1}]}] * 3 for k in st.UPPER.values()
    }
    monkeypatch.setattr(st, "check_inputs", lambda *args: {})
    monkeypatch.setattr(st, "training", lambda *args: (choices, traces))

    def fake_trials(folder, expected, selected, modes):
        assert modes == (st.MODES if folder.name == "baseline" else ("wp-net",))
        scores = {f"wp-net-{i}": {k: task() for k in expected} for i in st.SEEDS}
        return scores, "a" * 64 if folder.name in ("baseline", "original") else "b" * 64

    monkeypatch.setattr(st, "load_trials", fake_trials)
    monkeypatch.setattr(st, "lines", lambda path: [])
    result = st.summarize(None, tmp_path, tmp_path / "baseline", tmp_path, tmp_path)
    assert result == json.loads((tmp_path / "transition.json").read_text())
    with (tmp_path / "transition.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3 * len(st.UPPER) and all(r["selected_train_loss"] == "2" for r in rows)
    assert result["models"]["control"]["episodes"] == 471
    assert result["pairs"]["transition minus control"]["spl"]["ci95"] == [0, 0]


def test_wp_net_only_folder_without_direct_tracking(tmp_path, monkeypatch):
    from scripts import summarize_waypoint as waypoint

    folder = tmp_path / "eval"
    folder.mkdir()
    key = ("scene", "episode")
    choices = [{"epoch": 1, "sha256": str(seed) * 64} for seed in st.SEEDS]
    scores, services, hashes, episodes, audit = {}, {}, {}, [], []
    for seed in st.SEEDS:
        name = f"wp-net-{seed}"
        scores[name] = {key: task()}
        scores[name][key].pop("reached")
        hashes[name] = choices[seed]["sha256"]
        services[name] = {
            "kind": name,
            "seed": seed,
            "epoch": 1,
            "planner": "tof",
            "text_split": "benchmark",
            "tof_sha256": "f" * 64,
            "checkpoint_sha256": hashes[name],
        }
        mark = {"policy": name, "scene": key[0], "episode": key[1]}
        command = {
            "waypoint": [1, 0],
            "base": [0, 0, 0],
            "model_action3": [0, 0, 0],
            "tof_min_m": [1, 2, 3, 4],
        }
        episodes.append({**mark, "termination": "model_stop", "commands": [command]})
        audit.append(
            {
                **mark,
                "steps": 1,
                "termination": "model_stop",
                "actual_success": True,
                "decision_only_success": True,
            }
        )
    protocol = {"waypoint_services": services, "tof_sha256": "f" * 64, "checkpoint_sha256": hashes}
    monkeypatch.setattr(waypoint, "validate_run", lambda *_: (scores, protocol))
    for path, rows in [("episode_results", episodes), ("episode_reach", audit)]:
        (folder / f"{path}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    rows, sha = waypoint.load_trials(tmp_path, {key: "go"}, choices, ("wp-net",))
    assert sha == "f" * 64 and rows["wp-net-0"][key]["reached"] == 1
