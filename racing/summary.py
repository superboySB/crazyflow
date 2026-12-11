"""Verify and summarize the four final racing models without running them."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

METHODS = ("ppo", "bptt", "supertrack", "supermimic")
COMMON_KEYS = (
    "reference_sha256",
    "actor_initial_hash",
    "observation_norm_hash",
    "prefix_hash",
    "eval_initial_hash",
)
LEARNING_SOURCES = tuple(
    f"racing/{name}.py"
    for name in (
        "task",
        "rotations",
        "dynamics",
        "reference",
        "networks",
        "ppo",
        "differentiable",
        "world_model",
        "replay",
        "config",
        "train",
        "experiment",
        "evaluate",
    )
)
CONFIG_SOURCES = tuple(f"racing/configs/{name}.toml" for name in ("common", *METHODS))
EXPECTED_TRANSITIONS = 2_182_144
EXPECTED_STEPS = 6_936
EXPECTED_DURATION = 69.36


def json_hash(value):
    """Hash the same canonical JSON representation as the evaluator."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_sha(path):
    """Stream large models and rollouts without unpickling them."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def common_config(config):
    """Only the declared actor LR schedule may vary between methods."""
    result = dict(config)
    result.pop("actor_lr_final", None)
    return result


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value, message, *, minimum=0.0):
    _require(isinstance(value, (int, float)) and math.isfinite(value) and value >= minimum, message)


def load_runs(root):
    """Read final records and verify the actual checkpoint and rollout bytes."""
    runs = {}
    for method in METHODS:
        directory = Path(root) / method
        paths = {
            "metadata": directory / "metadata.json",
            "metrics": directory / "evaluation" / "metrics.json",
            "curve": directory / "curve.json",
            "checkpoint": directory / "last.pkl",
            "rollout": directory / "evaluation" / "rollout.npz",
        }
        records = {
            key: json.loads(paths[key].read_text()) for key in ("metadata", "metrics", "curve")
        }
        hashes = {key: file_sha(path) for key, path in paths.items()}
        for record in (records["metadata"], records["metrics"]):
            _require(
                record["checkpoint_sha256"] == hashes["checkpoint"],
                f"{method}: checkpoint bytes changed",
            )
        _require(
            records["metrics"]["rollout_sha256"] == hashes["rollout"],
            f"{method}: rollout bytes changed",
        )
        runs[method] = {
            **records,
            "paths": {key: str(path) for key, path in paths.items()},
            "sha256": hashes,
        }
    return runs


def validate_runs(runs, *, check_current_sources=True, repo_root="."):
    """Reject changed controls; fixtures may explicitly disable local source checks."""
    _require(set(runs) == set(METHODS), "Exactly four final trained methods are required")
    first = runs[METHODS[0]]["metadata"]
    common = common_config(first["config"])
    common_hash = json_hash(common)
    physics_hash = json_hash(first["physics"])
    task_hash = runs[METHODS[0]]["metrics"]["task_sha256"]
    sources = {
        source: first["source_sha256"][source] for source in (*LEARNING_SOURCES, *CONFIG_SOURCES)
    }
    physics_sources = first["physics"]["source_sha256"]
    if check_current_sources:
        for source, recorded in {**physics_sources, **sources}.items():
            _require(
                file_sha(Path(repo_root) / source) == recorded, f"Current source differs: {source}"
            )
        _require(
            file_sha(Path(repo_root) / common["reference"]) == first["reference_sha256"],
            "Current reference bytes changed",
        )
    schedules = {}
    for method in METHODS:
        run = runs[method]
        meta, metrics, curve = run["metadata"], run["metrics"], run["curve"]
        cfg = meta["config"]
        prefix = f"{method}: "
        _require(meta["status"] == metrics["status"] == "complete", prefix + "run is incomplete")
        _require(meta["method"] == metrics["method"] == method, prefix + "method label changed")
        _require(
            meta["checkpoint_sha256"] == metrics["checkpoint_sha256"],
            prefix + "evaluated checkpoint differs",
        )
        _require(
            json_hash(common_config(cfg)) == common_hash, prefix + "shared configuration differs"
        )
        _require(json_hash(meta["physics"]) == physics_hash, prefix + "physical model differs")
        _require(metrics["task_sha256"] == task_hash, prefix + "evaluation task differs")
        _require(
            json_hash(metrics["config"]) == metrics["config_sha256"] == json_hash(cfg),
            prefix + "evaluation recipe differs",
        )
        for key in COMMON_KEYS:
            _require(meta[key] == metrics[key] == first[key], prefix + key + " differs")
        for source, recorded in sources.items():
            _require(
                meta["source_sha256"].get(source) == recorded,
                prefix + "learning source differs: " + source,
            )
        expected = (
            cfg["warmup_steps"] + cfg["wm_only_steps"] + cfg["iterations"] * cfg["collect_steps"]
        ) * cfg["num_envs"]
        _require(expected == EXPECTED_TRANSITIONS, prefix + "unexpected physical sample budget")
        _require(
            meta["real_transitions"] == metrics["real_transitions"] == expected,
            prefix + "sample budget differs",
        )
        _require(
            meta["warmup_interactions"]
            == (cfg["warmup_steps"] + cfg["wm_only_steps"]) * cfg["num_envs"],
            prefix + "warmup budget differs",
        )
        _require(
            meta["final_iteration"] == metrics["iteration"] == cfg["iterations"],
            prefix + "final iteration differs",
        )
        _require(
            [row["iteration"] for row in curve] == list(range(1, cfg["iterations"] + 1)),
            prefix + "training curve is incomplete",
        )
        for row in curve:
            samples = (
                cfg["warmup_steps"] + cfg["wm_only_steps"] + row["iteration"] * cfg["collect_steps"]
            ) * cfg["num_envs"]
            _require(row["real_transitions"] == samples, prefix + "curve sample budget differs")
        _require(
            metrics["charged_training_seconds"] == curve[-1]["charged_training_seconds"],
            prefix + "evaluation timing differs from final curve",
        )
        _finite(
            meta["timing"]["charged_total_training_seconds"],
            prefix + "invalid charged training time",
        )
        _require(
            meta["timing"]["charged_total_training_seconds"] >= metrics["charged_training_seconds"],
            prefix + "total training time precedes final checkpoint",
        )
        _require(
            cfg["eval_envs"] == metrics["policy"]["num_rollouts"] == 64,
            prefix + "paired evaluation count differs",
        )
        _require(
            metrics["control_steps"] == EXPECTED_STEPS,
            prefix + "full-flight evaluation length differs",
        )
        _require(
            math.isclose(metrics["duration_s"], EXPECTED_DURATION, abs_tol=1e-9),
            prefix + "full-flight duration differs",
        )
        _require(
            math.isclose(cfg["dt"] * EXPECTED_STEPS, EXPECTED_DURATION, abs_tol=1e-9),
            prefix + "control timestep differs",
        )
        successes = metrics["per_rollout"]["success"]
        times = metrics["per_rollout"]["first_failure_or_finish_s"]
        _require(len(successes) == len(times) == 65, prefix + "nominal/paired rows differ")
        policy = metrics["policy"]
        _require(
            sum(successes[1:]) == policy["successful_rollouts"],
            prefix + "successful rollout count differs",
        )
        _require(
            math.isclose(sum(successes[1:]) / 64, policy["success_rate"]),
            prefix + "success rate differs",
        )
        for succeeded, duration in zip(successes, times, strict=True):
            _finite(duration, prefix + "invalid flown duration")
            _require(duration <= EXPECTED_DURATION + 1e-9, prefix + "flight exceeds reference")
            _require(
                not succeeded or math.isclose(duration, EXPECTED_DURATION, abs_tol=1e-9),
                prefix + "success reported before full flight",
            )
        _require(
            math.isclose(sum(times[1:]) / 64, policy["flown_s"], abs_tol=1e-8),
            prefix + "mean flown duration differs",
        )
        position = policy["successful_position_mean_m"]
        if policy["successful_rollouts"]:
            _finite(position, prefix + "successful-flight position error is invalid")
        else:
            _require(position is None, prefix + "failed run reports successful-flight error")
        inference = metrics["actor_inference"]
        _require(inference["batch_size"] == 1024, prefix + "actor inference batch differs")
        _finite(inference["batch_latency_median_ms"], prefix + "invalid actor inference timing")
        schedule = {
            "schedule": "constant" if cfg.get("actor_lr_final") is None else "cosine",
            "initial": cfg["actor_lr"],
            "final": cfg.get("actor_lr_final", cfg["actor_lr"]),
        }
        _require(
            all(meta["actor_learning_rate"][key] == value for key, value in schedule.items()),
            prefix + "LR schedule metadata differs",
        )
        schedules[method] = schedule
    return {
        "all_controls_match": True,
        "comparison": "method recipes with shared task, initialization and collected sample budget",
        "allowed_recipe_differences": ["actor_lr_final"],
        "expected_collected_transitions_per_method": EXPECTED_TRANSITIONS,
        "common_config_sha256": common_hash,
        "common_physics_sha256": physics_hash,
        "common_task_sha256": task_hash,
        **{key: first[key] for key in COMMON_KEYS},
        "source_sha256": sources,
        "current_sources_checked": check_current_sources,
        "actor_learning_rate": schedules,
    }


def summarize(root):
    """Write three small ignored records beside the final model folders."""
    root = Path(root)
    runs = load_runs(root)
    controls = validate_runs(runs)
    rows = []
    for method in METHODS:
        run = runs[method]
        meta, metrics = run["metadata"], run["metrics"]
        position = metrics["policy"]["successful_position_mean_m"]
        rows.append(
            {
                "method": method,
                "success_rate": metrics["policy"]["success_rate"],
                "position_mean_mm": None if position is None else 1000 * position,
                "flown_s": metrics["policy"]["flown_s"],
                "charged_training_s": meta["timing"]["charged_total_training_seconds"],
                "actor_batch1024_median_ms": metrics["actor_inference"]["batch_latency_median_ms"],
                "collected_transitions": meta["real_transitions"],
                "actor_lr_schedule": controls["actor_learning_rate"][method]["schedule"],
                "actor_lr_initial": controls["actor_learning_rate"][method]["initial"],
                "actor_lr_final": controls["actor_learning_rate"][method]["final"],
                "checkpoint": run["paths"]["checkpoint"],
                "checkpoint_sha256": run["sha256"]["checkpoint"],
            }
        )
    result = {
        "schema_version": 1,
        "root": str(root),
        "control_checks": str(root / "control_checks.json"),
        "results": rows,
        "records": {
            method: {
                "config": run["metadata"]["config"],
                "paths": run["paths"],
                "sha256": run["sha256"],
            }
            for method, run in runs.items()
        },
        "metric_definition": (
            "Position is mean Euclidean error over successful perturbed full flights; "
            "null when none succeed. Success and flown duration include all 64 paired starts."
        ),
        "timing_definition": (
            "Charged total training includes shared prefix, initialization and cold compilation. "
            "Actor latency is warmed batch forward inference only."
        ),
    }
    for name, payload in (("summary", result), ("control_checks", controls)):
        (root / f"{name}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/racing/reproduce"))
    args = parser.parse_args()
    if not Path("/.dockerenv").is_file():
        parser.error("Use racing/run.sh; analysis runs inside Docker")
    summarize(args.root)


if __name__ == "__main__":
    main()
