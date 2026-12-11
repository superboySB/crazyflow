"""Paired, full-flight deterministic evaluation in actual Crazyflow physics.

The nominal initial state is row zero; all other rows are the same frozen
perturbed starts for every method. No learned model, exploration, reset or
500-step training time limit is used in evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from racing.config import Config, load_config
from racing.dynamics import CrazyfliePhysics
from racing.experiment import file_sha, load_checkpoint, tree_sha, write_json
from racing.networks import actor_network
from racing.ppo import deterministic
from racing.reference import load_reference
from racing.task import RacingTask


def json_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def make_rollout(task, policy, steps):
    """Return a pure function; failed worlds retain their first terminal state.

    The terminal step contributes to pre-failure errors. Later frozen states
    are retained for inspection but never counted as successful tracking.
    """

    def rollout(initial):
        n = initial.x.shape[0]

        def step(carry, index):
            x, prev_a, f, alive, first_failure = carry
            a = policy(task.features(x, f, prev_a))
            a = jnp.where(alive[:, None], a, 0.0)
            command = task.setpoint(a, f)
            candidate = task.physics.step(x, command)
            f1 = jnp.minimum(f + 1, task.n_frames - 1)
            finite = jnp.all(jnp.isfinite(candidate), -1)
            terminal = (~finite) | task.terminated(candidate, f1)
            candidate = jnp.where(finite[:, None], candidate, x)
            x1 = jnp.where(alive[:, None], candidate, x)
            first_failure = jnp.where(alive & terminal, index + 1, first_failure)
            next_alive = alive & ~terminal
            next_a = jnp.where(alive[:, None], a, prev_a)
            row = {"state": x1, "alive": next_alive, "a": a, "u": command}
            return (x1, next_a, f1, next_alive, first_failure), row

        final, rows = jax.lax.scan(
            step,
            (
                initial.x,
                initial.prev_a,
                initial.f,
                jnp.ones(n, dtype=jnp.bool_),
                jnp.full(n, steps, dtype=jnp.int32),
            ),
            jnp.arange(steps),
        )
        states = jnp.concatenate((initial.x[None], rows["state"]), 0)
        alive = jnp.concatenate((jnp.ones((1, n), dtype=jnp.bool_), rows["alive"]), 0)
        return {
            "state": states,
            "alive": alive,
            "a": rows["a"],
            "u": rows["u"],
            "first_failure_step": final[-1],
        }

    return rollout


def summarize_arrays(errors, alive, first_failure_step, dt):
    """NumPy-only aggregation, independently tested with failed trajectories."""
    alive = np.asarray(alive, dtype=bool)
    until = np.asarray(first_failure_step, dtype=np.int64)
    n_steps = alive.shape[0] - 1
    if alive.shape[1] < 2:
        raise ValueError("Evaluation needs nominal row zero and at least one perturbed start")
    include = np.arange(n_steps + 1)[:, None] <= until[None]
    succeeded = alive[-1]
    perturbed = np.arange(alive.shape[1]) > 0
    ok = succeeded & perturbed

    def mean(values):
        return float(np.mean(values)) if np.size(values) else None

    def maximum(values):
        return float(np.max(values)) if np.size(values) else None

    policy = {
        "num_rollouts": int(perturbed.sum()),
        "successful_rollouts": int(ok.sum()),
        "success_rate": float(succeeded[perturbed].mean()),
        "flown_s": float(np.mean(until[perturbed]) * dt),
        "terminal_survival_fraction": float(alive[-1, perturbed].mean()),
        "successful_position_mean_m": mean(np.asarray(errors["pos"])[:, ok]),
        "successful_worst_rollout_position_mean_m": maximum(
            np.asarray(errors["pos"])[:, ok].mean(axis=0)
        ),
        "successful_rotation_mean_rad": mean(np.asarray(errors["rot"])[:, ok]),
        "successful_velocity_mean_m_s": mean(np.asarray(errors["vel"])[:, ok]),
        "successful_body_rate_mean_rad_s": mean(np.asarray(errors["ang"])[:, ok]),
        "successful_position_max_m": maximum(np.asarray(errors["pos"])[round(1 / dt) :, ok]),
    }
    # Both rollout-weighted and frame-weighted statistics are supplied. A short
    # failed flight must not disappear from a successful-only error average.
    all_errors = {}
    for name, values in errors.items():
        values = np.asarray(values)
        per_rollout = np.sum(np.where(include, values, 0.0), axis=0) / np.sum(include, axis=0)
        selected = values[:, perturbed][include[:, perturbed]]
        all_errors[name] = {
            "mean_over_rollout_means": float(per_rollout[perturbed].mean()),
            "mean_over_valid_frames": float(selected.mean()),
            "worst_rollout_mean": float(per_rollout[perturbed].max()),
            "worst_valid_frame": float(selected.max()),
            "p95_valid_frame": float(np.quantile(selected, 0.95)),
        }
    nominal_pos = np.asarray(errors["pos"])[:, 0]
    nominal = {
        "success": bool(succeeded[0]),
        "flown_s": float(until[0] * dt),
        "full_flight_position_rmse_m": float(np.sqrt(np.mean(nominal_pos**2)))
        if succeeded[0]
        else None,
        "pre_failure_position_rmse_m": float(np.sqrt(np.mean(nominal_pos[include[:, 0]] ** 2))),
        "pre_failure_position_mean_m": float(nominal_pos[include[:, 0]].mean()),
    }
    return {
        "policy": policy,
        "nominal": nominal,
        "all_rollouts_before_first_failure": all_errors,
        "per_rollout": {
            "success": succeeded.tolist(),
            "first_failure_or_finish_s": (until * dt).tolist(),
        },
        "metric_definition": {
            "policy": (
                "perturbed rows only, successful-flight mean Euclidean error; "
                "initial frame included"
            ),
            "all_rollouts": (
                "perturbed rows only, includes initial and first terminal frame; "
                "frozen later frames excluded"
            ),
            "flown_s": "first hard failure time, or full-flight duration for success",
            "nominal": (
                "row zero; full-flight RMSE is null if it fails; pre-failure RMSE also supplied"
            ),
            "position_max": (
                "largest position error among successful perturbed rows after first second"
            ),
        },
    }


def inference_benchmark(cfg, actor, norm, features, batch_size=1024, repeats=10):
    """Only normalized actor forward pass; geometry, physics and WM are excluded."""
    network = actor_network(cfg)
    function = jax.jit(
        lambda parameters, statistics, x: deterministic(network, parameters, statistics, x)
    )
    x = features[jnp.arange(batch_size) % features.shape[0]]
    before = time.perf_counter()
    executable = function.lower(actor.params, norm, x).compile()
    compilation_seconds = time.perf_counter() - before
    for _ in range(5):
        jax.block_until_ready(executable(actor.params, norm, x))
    times = []
    for _ in range(repeats):
        before = time.perf_counter()
        jax.block_until_ready(executable(actor.params, norm, x))
        times.append(time.perf_counter() - before)
    median = float(np.median(times))
    return {
        "batch_size": batch_size,
        "repeats": repeats,
        "warmup_calls": 5,
        "compile_seconds": compilation_seconds,
        "batch_latency_median_ms": median * 1000,
        "batch_latency_min_ms": float(np.min(times)) * 1000,
        "batch_latency_max_ms": float(np.max(times)) * 1000,
        "actions_per_second_from_batch_median": batch_size / median,
        "scope": (
            "frozen input normalization + actor MLP + tanh; synchronized warmed batch; "
            "no WM, features or physics"
        ),
    }


def evaluate(*, checkpoint=None, shared, output, baseline=False, config=None):
    if not Path("/.dockerenv").is_file():
        raise RuntimeError("Use racing/run.sh; evaluation is Docker-only")
    output, shared = Path(output), Path(shared)
    shared_path = shared / "shared.pkl" if shared.is_dir() else shared
    common = load_checkpoint(shared_path)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing evaluation {output}")
    output.mkdir(parents=True, exist_ok=True)
    ck = None if baseline else load_checkpoint(checkpoint)
    cfg = load_config(config) if baseline else Config(**ck["config"])
    initial = common["evaluation_state"]
    initial_hash = tree_sha(initial)
    if initial_hash != common["eval_initial_hash"]:
        raise ValueError("Shared evaluation state no longer matches its recorded hash")
    if not baseline and initial_hash != ck["eval_initial_hash"]:
        raise ValueError("Checkpoint was trained with different evaluation initial states")
    if json_hash(cfg.common_dictionary()) != json_hash(
        Config(**common["identity"]["config"]).common_dictionary()
    ):
        raise ValueError("Checkpoint/config differs from the frozen common configuration")
    if not np.all(np.asarray(initial.f) == 0) or not np.all(np.asarray(initial.age) == 0):
        raise ValueError("Full-flight evaluation must start at reference frame zero, age zero")
    if not np.all(np.isfinite(np.asarray(initial.x))):
        raise ValueError("Evaluation initial states must be finite")
    if initial.x.shape[0] != cfg.eval_envs + 1:
        raise ValueError("Expected nominal row followed by exactly eval_envs paired starts")
    reference_hash = file_sha(cfg.reference)
    if reference_hash != common["identity"]["reference_sha256"]:
        raise ValueError("Reference has changed since common data collection")
    physics = CrazyfliePhysics(cfg.drone, cfg.dt, cfg.substeps)
    task = RacingTask(cfg, load_reference(cfg.reference), physics)
    norm = common["norm"] if baseline else ck["norm"]
    if tree_sha(norm) != tree_sha(common["norm"]):
        raise ValueError("Evaluation normalization differs from the frozen common normalizer")
    if baseline:

        def policy(features):
            return jnp.zeros(features.shape[:-1] + (4,), dtype=features.dtype)

        method = "baseline"
    else:
        network = actor_network(cfg)

        def policy(features):
            return deterministic(network, ck["actor"].params, norm, features)

        method = ck["method"]
    iteration = 0 if baseline else int(ck["iteration"])
    real_transitions = (
        int(common["warmup_transitions"]) if baseline else int(ck["real_transitions"])
    )
    charged_training_seconds = None
    if method == "untrained":
        if tree_sha(ck["actor"].params) != common["actor_initial_hash"]:
            raise ValueError("Untrained baseline does not match the shared initial actor")
        charged_training_seconds = float(common.get("preparation_seconds", 0.0))
    elif not baseline:
        curve_path = Path(checkpoint).parent / "curve.json"
        if not curve_path.exists():
            raise ValueError("A trained checkpoint needs its recorded training curve for timing")
        curve = json.loads(curve_path.read_text())
        matches = [row for row in curve if row["iteration"] == iteration]
        if len(matches) != 1 or int(matches[0]["real_transitions"]) != real_transitions:
            raise ValueError("Checkpoint iteration/sample budget does not match its training curve")
        charged_training_seconds = float(matches[0]["charged_training_seconds"])
    steps = task.n_frames - 1
    before = time.perf_counter()
    executable = jax.jit(make_rollout(task, policy, steps)).lower(initial).compile()
    compile_seconds = time.perf_counter() - before
    before = time.perf_counter()
    result = executable(initial)
    jax.block_until_ready(result["state"])
    evaluation_seconds = time.perf_counter() - before
    frames = jnp.broadcast_to(jnp.arange(task.n_frames)[:, None], result["state"].shape[:2])
    errors = jax.device_get(task.errors(result["state"], frames))
    result = jax.device_get(result)
    metrics = summarize_arrays(errors, result["alive"], result["first_failure_step"], cfg.dt)
    task_definition = {
        "reference_sha256": reference_hash,
        "physics": physics.metadata(),
        "mdp": {
            "dt": cfg.dt,
            "action_scale": cfg.action_scale,
            "episode_steps_train_only": cfg.episode_steps,
            "features": "NDM 73 plus RPM/hover_RPM four",
            "reward": "official quadrotor kernels",
            "termination_m": 1.0,
        },
    }
    metrics.update(
        schema_version=1,
        status="complete",
        method=method,
        config=cfg.dictionary(),
        reference_sha256=reference_hash,
        eval_initial_hash=initial_hash,
        observation_norm_hash=tree_sha(norm),
        actor_initial_hash=common["actor_initial_hash"],
        prefix_hash=common["prefix_hash"],
        shared_file_sha256=file_sha(shared_path),
        config_sha256=json_hash(cfg.dictionary()),
        task_sha256=json_hash(task_definition),
        checkpoint_sha256=None if baseline else file_sha(checkpoint),
        iteration=iteration,
        real_transitions=real_transitions,
        charged_training_seconds=charged_training_seconds,
        control_steps=steps,
        duration_s=steps * cfg.dt,
        timing={"compile_seconds": compile_seconds, "evaluation_seconds": evaluation_seconds},
        actor_inference=None
        if baseline
        else inference_benchmark(
            cfg, ck["actor"], norm, task.features(initial.x, initial.f, initial.prev_a)
        ),
        evaluation=(
            "actual Crazyflow physics; deterministic actor; "
            "no reset, exploration or training episode timeout"
        ),
        jax_devices=[str(device) for device in jax.devices()],
    )
    np.savez_compressed(
        output / "rollout.npz",
        **result,
        **{"error_" + key: value for key, value in errors.items()},
        **{"reference_" + key: np.asarray(task.ref[key]) for key in task.ref},
        dt=cfg.dt,
        reference_sha256=reference_hash,
        eval_initial_hash=initial_hash,
    )
    metrics["rollout_sha256"] = file_sha(output / "rollout.npz")
    write_json(output / "metrics.json", metrics)
    if baseline or method == "untrained":
        write_json(
            output.parent / "metadata.json",
            {
                "method": method,
                "status": "complete",
                "config": cfg.dictionary(),
                "physics": physics.metadata(),
                "reference_sha256": reference_hash,
                "actor_initial_hash": common["actor_initial_hash"],
                "observation_norm_hash": tree_sha(norm),
                "prefix_hash": common["prefix_hash"],
                "eval_initial_hash": initial_hash,
                "checkpoint_sha256": None if baseline else file_sha(checkpoint),
                "kind": (
                    "zero normalized residual; no learned weights and no training"
                    if baseline
                    else (
                        "shared initial random actor with shared frozen input statistics; "
                        "no policy training"
                    )
                ),
            },
        )
    print(
        json.dumps({"method": method, **metrics["policy"], "timing": metrics["timing"]}, indent=2),
        flush=True,
    )
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--shared", type=Path, default=Path("outputs/racing/reproduce/shared"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--config", default="racing/configs/common.toml")
    args = parser.parse_args(argv)
    if not args.baseline and args.checkpoint is None:
        parser.error("--checkpoint is required unless --baseline is selected")
    if args.baseline and args.checkpoint is not None:
        parser.error("--baseline uses no checkpoint")
    evaluate(
        checkpoint=args.checkpoint,
        shared=args.shared,
        output=args.output,
        baseline=args.baseline,
        config=args.config,
    )


if __name__ == "__main__":
    main()
