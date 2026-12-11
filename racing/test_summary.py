"""Final-only result validation must reject mismatched controls and artifacts."""

import json
from copy import deepcopy

import pytest

from racing.config import Config
from racing.summary import (
    COMMON_KEYS,
    CONFIG_SOURCES,
    EXPECTED_DURATION,
    EXPECTED_TRANSITIONS,
    LEARNING_SOURCES,
    METHODS,
    file_sha,
    json_hash,
    load_runs,
    validate_runs,
)


@pytest.fixture
def runs():
    result = {}
    for method in METHODS:
        cfg = Config().dictionary()
        cfg["save_every"] = 0
        if method != "ppo":
            cfg["actor_lr_final"] = 3e-5
        schedule = {
            "schedule": "constant" if method == "ppo" else "cosine",
            "initial": cfg["actor_lr"],
            "final": cfg.get("actor_lr_final", cfg["actor_lr"]),
        }
        hashes = {key: key + "_same" for key in COMMON_KEYS}
        meta = {
            "status": "complete",
            "method": method,
            "config": cfg,
            "physics": {"source_sha256": {"core.py": "core_same"}},
            "source_sha256": {path: "source_same" for path in (*LEARNING_SOURCES, *CONFIG_SOURCES)},
            "real_transitions": EXPECTED_TRANSITIONS,
            "warmup_interactions": 84992,
            "final_iteration": 512,
            "checkpoint_sha256": method + "_model",
            "timing": {"charged_total_training_seconds": 10.0},
            "actor_learning_rate": schedule,
            **hashes,
        }
        metrics = {
            "status": "complete",
            "method": method,
            "config": deepcopy(cfg),
            "config_sha256": json_hash(cfg),
            "task_sha256": "task_same",
            "checkpoint_sha256": meta["checkpoint_sha256"],
            "rollout_sha256": method + "_rollout",
            "real_transitions": EXPECTED_TRANSITIONS,
            "iteration": 512,
            "charged_training_seconds": 9.0,
            "control_steps": 6936,
            "duration_s": EXPECTED_DURATION,
            "policy": {
                "num_rollouts": 64,
                "successful_rollouts": 64,
                "success_rate": 1.0,
                "flown_s": EXPECTED_DURATION,
                "successful_position_mean_m": 0.002,
            },
            "per_rollout": {
                "success": [True] * 65,
                "first_failure_or_finish_s": [EXPECTED_DURATION] * 65,
            },
            "actor_inference": {"batch_size": 1024, "batch_latency_median_ms": 0.06},
            **hashes,
        }
        curve = [
            {
                "iteration": i,
                "real_transitions": (332 + i * 16) * 256,
                "charged_training_seconds": 9.0,
            }
            for i in range(1, 513)
        ]
        result[method] = {"metadata": meta, "metrics": metrics, "curve": curve}
    return result


def test_final_only_protocol_allows_declared_schedule_and_no_intermediate_models(runs):
    checks = validate_runs(runs, check_current_sources=False)
    assert checks["all_controls_match"]
    assert not checks["current_sources_checked"]
    assert checks["expected_collected_transitions_per_method"] == 2182144
    assert checks["actor_learning_rate"]["ppo"]["schedule"] == "constant"
    assert checks["actor_learning_rate"]["bptt"]["final"] == 3e-5


@pytest.mark.parametrize("key", ["horizon", "actor_lr", "eval_seed", "num_envs", "wm_window"])
def test_other_configuration_changes_are_rejected(runs, key):
    runs["bptt"]["metadata"]["config"][key] *= 2
    with pytest.raises(ValueError, match="shared configuration"):
        validate_runs(runs, check_current_sources=False)


@pytest.mark.parametrize(
    ("record", "key", "value", "message"),
    [
        ("metadata", "status", "failed", "incomplete"),
        ("metadata", "real_transitions", 1, "sample budget"),
        ("metadata", "final_iteration", 448, "final iteration"),
        ("metadata", "prefix_hash", "other", "prefix_hash"),
        ("metrics", "checkpoint_sha256", "other", "checkpoint"),
        ("metrics", "config_sha256", "other", "evaluation recipe"),
        ("metrics", "task_sha256", "other", "evaluation task"),
        ("metrics", "control_steps", 500, "evaluation length"),
    ],
)
def test_incomplete_or_mismatched_records_are_rejected(runs, record, key, value, message):
    runs["bptt"][record][key] = value
    with pytest.raises(ValueError, match=message):
        validate_runs(runs, check_current_sources=False)


def test_changed_learning_source_and_false_full_flight_claim_are_rejected(runs):
    runs["bptt"]["metadata"]["source_sha256"][LEARNING_SOURCES[0]] = "other"
    with pytest.raises(ValueError, match="learning source"):
        validate_runs(runs, check_current_sources=False)
    runs["bptt"]["metadata"]["source_sha256"][LEARNING_SOURCES[0]] = "source_same"
    runs["bptt"]["metrics"]["per_rollout"]["first_failure_or_finish_s"][1] = 1.0
    with pytest.raises(ValueError, match="success reported before full flight"):
        validate_runs(runs, check_current_sources=False)


def test_failed_flights_can_be_reported_without_survivor_error(runs):
    metrics = runs["ppo"]["metrics"]
    metrics["policy"].update(
        successful_rollouts=0, success_rate=0.0, flown_s=1.0, successful_position_mean_m=None
    )
    metrics["per_rollout"] = {"success": [False] * 65, "first_failure_or_finish_s": [1.0] * 65}
    assert validate_runs(runs, check_current_sources=False)["all_controls_match"]


@pytest.mark.parametrize("changed", ["racing/train.py", *CONFIG_SOURCES])
def test_current_source_and_reference_bytes_are_checked_by_default(tmp_path, runs, changed):
    paths = (*LEARNING_SOURCES, *CONFIG_SOURCES, "core.py", "racing/data/reference.npz")
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
    for run in runs.values():
        meta = run["metadata"]
        meta["source_sha256"] = {
            name: file_sha(tmp_path / name) for name in (*LEARNING_SOURCES, *CONFIG_SOURCES)
        }
        meta["physics"]["source_sha256"]["core.py"] = file_sha(tmp_path / "core.py")
        for record in (meta, run["metrics"]):
            record["reference_sha256"] = file_sha(tmp_path / "racing/data/reference.npz")
    assert validate_runs(runs, repo_root=tmp_path)["current_sources_checked"]
    (tmp_path / changed).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Current source differs: " + changed):
        validate_runs(runs, repo_root=tmp_path)


@pytest.mark.parametrize("source", CONFIG_SOURCES)
def test_config_source_changes_between_methods_are_rejected(runs, source):
    runs["bptt"]["metadata"]["source_sha256"][source] = "changed"
    with pytest.raises(ValueError, match="learning source differs: " + source):
        validate_runs(runs, check_current_sources=False)


@pytest.mark.parametrize("artifact", ["checkpoint", "rollout"])
def test_load_runs_verifies_actual_artifact_bytes(tmp_path, runs, artifact):
    for method, run in runs.items():
        directory = tmp_path / method
        evaluation = directory / "evaluation"
        evaluation.mkdir(parents=True)
        checkpoint = directory / "last.pkl"
        rollout = evaluation / "rollout.npz"
        checkpoint.write_bytes(method.encode())
        rollout.write_bytes((method + "_trace").encode())
        run["metadata"]["checkpoint_sha256"] = file_sha(checkpoint)
        run["metrics"]["checkpoint_sha256"] = file_sha(checkpoint)
        run["metrics"]["rollout_sha256"] = file_sha(rollout)
        (directory / "metadata.json").write_text(json.dumps(run["metadata"]))
        (directory / "curve.json").write_text(json.dumps(run["curve"]))
        (evaluation / "metrics.json").write_text(json.dumps(run["metrics"]))
    loaded = load_runs(tmp_path)
    assert validate_runs(loaded, check_current_sources=False)["all_controls_match"]
    target = (
        tmp_path / "ppo" / ("last.pkl" if artifact == "checkpoint" else "evaluation/rollout.npz")
    )
    target.write_bytes(b"changed")
    with pytest.raises(ValueError, match=artifact + " bytes changed"):
        load_runs(tmp_path)
