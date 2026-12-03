"""Single-GPU asynchronous APPO runtime with owned, immutable rollout packets.

One sampler thread and the learner share one JAX device. The bounded queue
decouples their schedules; no process pickle, mutable weight buffer, or second
GPU participates in a trial. Environment state and observation moments belong
to the sampler. Model snapshots are published atomically at learner boundaries.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import queue
import signal
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from crazyflow.tof.appo import APPOBatch, make_learner
from crazyflow.tof.config import env_config, load_config
from crazyflow.tof.logging import NAVIGATION_METRIC_SEMANTICS, TrainingLogger
from crazyflow.tof.policy import save_policy_pair
from crazyflow.tof.rewards import reward_names
from crazyflow.tof.staging import APPOStagingPool
from crazyflow.tof.train import (
    NAVIGATION_SCENE_DIAGNOSTIC_NAMES,
    ROLLOUT_DIAGNOSTIC_NAMES,
    exploration_logstd,
    invariant_training_config,
    make_agent,
    make_rollout,
    randomize_initial_episode_lengths,
    resume_environment_config,
    save_training_snapshot,
    source_hash,
)


class SnapshotStore:
    """Atomically publish an immutable parameters/version pair."""

    def __init__(self, params: Any, version: int) -> None:
        self._value = (params, version)
        self._lock = threading.Lock()

    def read(self) -> tuple[Any, int]:
        """Keep a strong reference to a complete snapshot while sampling."""
        with self._lock:
            return self._value

    def publish(self, params: Any, version: int) -> None:
        """Swap references; JAX arrays are never mutated or donated."""
        with self._lock:
            self._value = (params, version)


@dataclasses.dataclass(frozen=True)
class Packet:
    """Owned rollout arrays, compact diagnostics and a coherent sampler cut."""

    batch: APPOBatch
    metrics: dict[str, Any]
    state: Any
    actor_rng: Any
    runtime: dict[str, Any]
    collection_seconds: float
    collected_batches: int
    produced_at: float
    queue_wait_seconds: float


def rollout_metrics(collected: Any) -> dict[str, Any]:
    """Reduce the existing task diagnostics without changing its MDP."""
    transitions = collected.transitions
    totals = collected.episode_stats.sum(axis=0)
    result = {
        "episode_stats": totals,
        "curriculum_success_rate": totals[1] / jnp.maximum(totals[0], 1),
        "reward_components": collected.reward_components.mean(axis=0),
        "level_stats": collected.level_stats.sum(axis=0),
        "yaw_saturation": jnp.mean(jnp.abs(jnp.tanh(transitions.actions[..., 2])) >= 0.99),
        "yaw_mean_saturation": jnp.mean(jnp.abs(jnp.tanh(transitions.means[..., 2])) >= 0.99),
        "yaw_sample_abs": jnp.mean(jnp.abs(jnp.tanh(transitions.actions[..., 2]))),
        "yaw_mean_abs": jnp.mean(jnp.abs(jnp.tanh(transitions.means[..., 2]))),
        "yaw_raw_mean_abs": jnp.mean(jnp.abs(transitions.means[..., 2])),
        "appo_actor_normalizer_samples": collected.actor_norm.count,
        "appo_critic_normalizer_samples": collected.critic_norm.count,
    }
    for index, name in enumerate(ROLLOUT_DIAGNOSTIC_NAMES):
        values = collected.diagnostics[:, index]
        if name.endswith("identity_error"):
            value = jnp.max(values)
        elif name == "yaw_rate_abs_rad_s":
            value = values.sum() / jnp.maximum(collected.diagnostics[:, 8].sum(), 1e-12)
        elif name in NAVIGATION_SCENE_DIAGNOSTIC_NAMES:
            value = values.sum() / jnp.maximum(collected.diagnostics[:, 16].sum(), 1e-12)
        else:
            value = values.mean()
        result[name] = value
    return result


def make_collector(env: Any, actor: Any, critic: Any, cfg: dict[str, Any]) -> Any:
    """Keep the original scan; retain its final bootstrap observation explicitly."""
    rollout = make_rollout(env, actor, critic, cfg)

    @jax.jit
    def collect(agent: Any, state: Any, version: jax.Array) -> tuple[Any, ...]:
        collected = rollout(agent, state)
        # For reference semantics next_features[t] equals critic_obs[t+1].
        # Preserve the last one explicitly, including a rollout ending in reset.
        transitions = collected.transitions._replace(
            next_critic_obs=collected.transitions.next_critic_obs[-1:]
        )
        batch = APPOBatch(
            transitions=transitions,
            behavior_logstd=exploration_logstd(agent.train.params),
            behavior_version=version,
            actor_norm=agent.actor_norm,
            critic_norm=agent.critic_norm,
            next_actor_norm=collected.actor_norm,
            next_critic_norm=collected.critic_norm,
        )
        return batch, collected.state, collected.rng, rollout_metrics(collected)

    return collect


def training_record(
    host: dict[str, Any],
    cfg: dict[str, Any],
    environment: Any,
    iteration: int,
    elapsed: float,
    cycle: float,
    learner_seconds: float,
    packet: Packet,
    start_iteration: int,
    dropped_batches: int,
) -> dict[str, Any]:
    """Use the established policy-step axis; retain task and APPO diagnostics."""
    horizon, n = int(cfg["num_steps"]), int(cfg["num_envs"])
    batch_size = horizon * n
    episodes, successes, collisions, returns, lengths, instabilities, died, timeouts = host[
        "episode_stats"
    ]
    p_loss, v_loss, entropy, kl = host["losses"]
    denom = max(float(episodes), 1)
    record = {
        "iteration": iteration,
        "environment_steps": packet.collected_batches * horizon,
        "transitions": packet.collected_batches * batch_size,
        "seconds": elapsed,
        "update_seconds": cycle,
        "collection_and_learning_seconds": learner_seconds,
        "samples_per_second": batch_size / max(cycle, 1e-9),
        "end_to_end_samples_per_second": (iteration - start_iteration)
        * batch_size
        / max(elapsed, 1e-9),
        "episodes": int(episodes),
        "success_rate": float(successes / denom),
        "curriculum_success_rate": float(successes / denom),
        "collision_rate": float(collisions / denom),
        "instability_rate": float(instabilities / denom),
        "died_rate": float(died / denom),
        "timeout_rate": float(timeouts / denom),
        "episode_return": float(returns / denom),
        "episode_length": float(lengths / denom),
        "step_reward": float(np.sum(host["reward_components"])),
        "policy_loss": float(p_loss),
        "value_loss": float(v_loss),
        "entropy": float(entropy),
        "kl": float(kl),
        "lr": float(host["lr"]),
        "action_std": float(host["action_std"]),
        "minimum_action_std": float(host["minimum_action_std"]),
        "obstacle_min_distance": environment.obstacle_min_distance,
        "hover_hold_seconds": environment.hover_hold_seconds,
        "reward_speed_excess": environment.reward_speed_excess,
        "reward_speed_match": environment.reward_speed_match,
        "map_generation": packet.runtime["generation"],
        "appo_collection_seconds": packet.collection_seconds,
        "appo_learner_seconds": learner_seconds,
        "appo_queue_age_seconds": time.perf_counter() - packet.produced_at,
        "appo_sampler_queue_wait_seconds": packet.queue_wait_seconds,
        "appo_dropped_batches": dropped_batches,
        "appo_collected_transitions": packet.collected_batches * batch_size,
        "appo_consumed_transitions": iteration * batch_size,
        "appo_behavior_version": iteration - 1 - int(host["appo_policy_lag"]),
        "appo_latest_behavior_version": int(jax.device_get(packet.batch.behavior_version)),
        "appo_target_version": iteration - 1,
        "appo_learner_version": iteration,
    }
    for name in (
        "yaw_saturation",
        "yaw_mean_saturation",
        "yaw_sample_abs",
        "yaw_mean_abs",
        "yaw_raw_mean_abs",
        *ROLLOUT_DIAGNOSTIC_NAMES,
    ):
        if name in host:
            record[name] = float(host[name])
    record.update(
        {
            f"action_std_{name}": float(value)
            for name, value in zip(("roll", "pitch", "yaw", "thrust"), host["action_std_channels"])
        }
    )
    record.update(
        {
            f"reward_{name}": float(value)
            for name, value in zip(
                reward_names(environment.reward_profile), host["reward_components"]
            )
        }
    )
    for level, stats in enumerate(host["level_stats"]):
        count = max(float(stats[0]), 1)
        record.update(
            {
                f"level_{level}_episodes": int(stats[0]),
                f"level_{level}_success_rate": float(stats[1] / count),
                f"level_{level}_collision_rate": float(stats[2] / count),
                f"level_{level}_timeout_rate": float(stats[3] / count),
                f"level_{level}_sample_share": float(stats[4] / batch_size),
            }
        )
    record.update(
        {
            name: float(value)
            for name, value in host.items()
            if name.startswith("appo_") and np.ndim(value) == 0
        }
    )
    if not all(np.isfinite(value) for value in record.values()):
        raise FloatingPointError("Non-finite APPO training diagnostics")
    return record


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/training.yaml")
    parser.add_argument("--output", required=True)
    for name in ("num-envs", "num-steps", "iterations", "seed"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument(
        "--resume", help="Resume a coherent APPO checkpoint; discard in-flight work"
    )
    parser.add_argument("--warm-start", help="Load a historical learner; start a fresh sampler")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--tensorboard-interval", type=int)
    parser.add_argument("--tensorboard-seconds", type=float)
    parser.add_argument("--tensorboard-flush-seconds", type=float)
    return parser.parse_args()


def main() -> None:
    """Train APPO on exactly one device; checkpoint committed learner/sampler cuts."""
    args = _arguments()
    # Physics' SciPy array dispatch inspects torch.Tensor when Torch is present.
    # Complete this import before the sampler traces on another Python thread;
    # paired deployment exports require Torch even with TensorBoard disabled.
    __import__("torch")
    if args.resume and args.warm_start:
        raise ValueError("Choose --resume or --warm-start")
    devices = jax.devices()
    if devices[0].platform == "gpu" and len(devices) != 1:
        raise ValueError(
            "Each APPO trial requires exactly one visible GPU; select one with CUDA_VISIBLE_DEVICES"
        )
    device = devices[0]
    raw = load_config(args.config)
    environment = env_config(raw.get("environment", {}))
    cfg = dict(raw.get("training", {}))
    for name in ("num_envs", "num_steps", "iterations", "seed"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if args.smoke:
        cfg.update(num_envs=32, num_steps=16, iterations=6, num_minibatches=4, update_epochs=2)
    n = cfg.get("num_envs", {"gpu": 2048, "cpu": 32})
    cfg["num_envs"] = int(
        n["gpu" if device.platform == "gpu" else "cpu"] if isinstance(n, dict) else n
    )
    cfg.setdefault("num_steps", 120)
    cfg.setdefault("iterations", 12750)
    cfg.setdefault("seed", 42)
    cfg.setdefault("algorithm", "APPO")
    cfg.setdefault("ppo_variant", "rsl_reference")
    cfg.setdefault("normalization_timing", "online")
    cfg.setdefault("appo_replay_segments", 1)
    if cfg["algorithm"] != "APPO":
        raise ValueError("This runtime requires training.algorithm: APPO")
    if cfg["ppo_variant"] != "rsl_reference" or cfg["normalization_timing"] != "online":
        raise ValueError("This APPO task uses reference action and online observation semantics")
    if (
        environment.map_mode != "fixed_pool"
        or environment.enable_difficulty_curriculum
        or cfg.get("curriculum_schedule")
    ):
        raise ValueError("APPO preserves the current fixed-pool, no-curriculum ToF task")
    if min(cfg["num_envs"], cfg["num_steps"], cfg["iterations"]) < 1:
        raise ValueError("Environment count, horizon and iterations must be positive")
    if cfg["iterations"] * cfg["num_envs"] * cfg["num_steps"] > cfg.get(
        "max_transitions", float("inf")
    ):
        raise ValueError("Requested updates exceed max_transitions")
    queue_size = int(cfg.get("appo_queue_size", 1))
    if queue_size < 1:
        raise ValueError("appo_queue_size must be positive")
    staging = APPOStagingPool(
        capacity=int(cfg["appo_replay_segments"]),
        max_policy_lag=int(cfg.get("appo_max_policy_lag", 2)),
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if not args.resume and (output / "training.jsonl").exists():
        raise FileExistsError("Choose a fresh output directory or use --resume")
    checkpoint = (
        serialization.msgpack_restore(Path(args.resume or args.warm_start).read_bytes())
        if args.resume or args.warm_start
        else None
    )
    if args.resume and checkpoint.get("algorithm") != "APPO":
        raise ValueError("Full resume requires an APPO checkpoint; use --warm-start for PPO")
    if checkpoint is not None and checkpoint["env_config"] != environment.to_dict():
        raise ValueError("Checkpoint environment differs from the requested MDP")
    if args.resume and invariant_training_config(
        checkpoint["training_config"]
    ) != invariant_training_config(cfg):
        raise ValueError("Full resume requires the same APPO algorithm configuration")
    start_iteration = int(checkpoint["iteration"]) if args.resume else 0
    if start_iteration >= cfg["iterations"]:
        raise ValueError("Resume iterations must exceed the saved progress")
    with jax.default_device(device):
        agent, actor, critic = make_agent(
            cfg["seed"], environment.observation_size, environment.critic_observation_size, cfg
        )
        if checkpoint is not None:
            agent = serialization.from_state_dict(agent, checkpoint["agent"])
            agent = jax.device_put(agent, device)
        if args.resume:
            actor_rng = jax.device_put(checkpoint["actor_rng"], device)
        else:
            learner_rng, actor_rng = jax.random.split(agent.rng)
            agent = agent.replace(rng=learner_rng)
        learn = make_learner(actor, critic, cfg)
    snapshots = SnapshotStore(agent.train.params, start_iteration)
    packets: queue.Queue[Packet] = queue.Queue(maxsize=queue_size)
    initialized: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
    failures: queue.Queue[str] = queue.Queue()
    stop = threading.Event()
    shutdown_requested = threading.Event()

    def sampler() -> None:
        try:
            from crazyflow.tof.env import ToFEnv

            with jax.default_device(device):
                constructor = (
                    resume_environment_config(environment, checkpoint)
                    if checkpoint is not None
                    else environment
                )
                env = ToFEnv(
                    constructor, cfg["num_envs"], "gpu" if device.platform == "gpu" else "cpu"
                )
                sampler_agent = agent.replace(rng=actor_rng)
                state = env.reset(jax.random.PRNGKey(cfg["seed"] + 1))
                if args.resume:
                    state = serialization.from_state_dict(state, checkpoint["env_state"])
                    state = jax.device_put(state, device)
                    env.restore_runtime(checkpoint["env_runtime"])
                elif cfg.get("init_at_random_episode_length", False):
                    key, episode_key = jax.random.split(sampler_agent.rng)
                    sampler_agent = sampler_agent.replace(rng=key)
                    state = randomize_initial_episode_lengths(
                        state, episode_key, environment.max_episode_steps
                    )
                collect = make_collector(env, actor, critic, cfg)
                initialized.put(
                    {
                        "env_config": env.effective_config(),
                        "env_initial_config": env.effective_config(),
                    }
                )
                count = (
                    int(checkpoint.get("sampler_collected_batches", start_iteration))
                    if args.resume
                    else 0
                )
                previous_wait = 0.0
                while not stop.is_set():
                    params, version = snapshots.read()
                    sampler_agent = sampler_agent.replace(
                        train=sampler_agent.train.replace(params=params)
                    )
                    begin = time.perf_counter()
                    batch, state, key, metrics = collect(
                        sampler_agent, state, jnp.asarray(version, jnp.int32)
                    )
                    jax.block_until_ready((batch, state, key, metrics))
                    collection_seconds = time.perf_counter() - begin
                    sampler_agent = sampler_agent.replace(
                        rng=key,
                        actor_norm=batch.next_actor_norm,
                        critic_norm=batch.next_critic_norm,
                    )
                    count += 1
                    packet = Packet(
                        batch,
                        metrics,
                        state,
                        key,
                        env.runtime_state(),
                        collection_seconds,
                        count,
                        time.perf_counter(),
                        previous_wait,
                    )
                    begin = time.perf_counter()
                    while not stop.is_set():
                        try:
                            packets.put(packet, timeout=0.2)
                            break
                        except queue.Full:
                            pass
                    previous_wait = time.perf_counter() - begin
        except BaseException:
            failures.put(traceback.format_exc())
            stop.set()

    worker = threading.Thread(target=sampler, name="appo-sampler", daemon=True)
    old_handlers = {}
    if threading.current_thread() is threading.main_thread():

        def request_shutdown(_signum: int, _frame: Any) -> None:
            shutdown_requested.set()

        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, request_shutdown)
    worker.start()
    try:
        print(
            json.dumps(
                {
                    "event": "sampler_initializing",
                    "algorithm": "APPO",
                    "device": str(device),
                    "single_gpu": True,
                }
            ),
            flush=True,
        )
        while True:
            if shutdown_requested.is_set():
                raise InterruptedError("APPO interrupted before sampler initialization committed")
            try:
                sampler_metadata = initialized.get(timeout=1)
                break
            except queue.Empty:
                if not failures.empty():
                    raise RuntimeError(failures.get())
                if not worker.is_alive():
                    raise RuntimeError("Sampler exited during initialization")
        metadata = {
            **sampler_metadata,
            "requested_env_config": environment.to_dict(),
            "training_config": cfg,
            "algorithm": "APPO",
            "source_sha256": source_hash(),
            "obs_dim": environment.observation_size,
            "critic_obs_dim": environment.critic_observation_size,
            "hidden_dims": cfg.get("hidden_dims", [256, 256, 128, 64]),
            "seed": cfg["seed"],
            "num_envs": cfg["num_envs"],
            "device": str(device),
            "physics_gradients": False,
            "single_gpu": True,
            "normalization_owner": (
                "sampler; exact behavior-normalized inputs and final moments accompany every packet"
            ),
            "resume_semantics": (
                "committed learner and consumed sampler cut; in-flight packets discarded; "
                "replay staging starts empty; scheduling not bitwise deterministic"
            ),
            "tensorboard": {
                "step_unit": "environment_steps",
                "metric_semantics": NAVIGATION_METRIC_SEMANTICS,
            },
            "reference": {
                "name": "Motphys/UniLab",
                "commit": "1e152dc6452af90b483265b833beef3b90c79adb",
            },
            "warm_start": {
                "checkpoint_sha256": hashlib.sha256(Path(args.warm_start).read_bytes()).hexdigest()
            }
            if args.warm_start
            else None,
        }
        (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        history = output / "metadata"
        history.mkdir(exist_ok=True)
        (
            history / f"config-{start_iteration:06d}-{metadata['source_sha256'][:12]}.json"
        ).write_text(json.dumps(metadata, indent=2) + "\n")
        with (output / "events.jsonl").open("a") as events:
            events.write(
                json.dumps(
                    {
                        "event": "resume" if args.resume else "start",
                        "iteration": start_iteration,
                        "source_sha256": metadata["source_sha256"],
                        "checkpoint_sha256": hashlib.sha256(
                            Path(args.resume).read_bytes()
                        ).hexdigest()
                        if args.resume
                        else None,
                    }
                )
                + "\n"
            )
        options = {
            "enabled": not args.no_tensorboard and cfg.get("tensorboard", True),
            "interval": args.tensorboard_interval or int(cfg.get("tensorboard_interval", 1)),
            "interval_seconds": args.tensorboard_seconds
            if args.tensorboard_seconds is not None
            else float(cfg.get("tensorboard_seconds", 10)),
            "flush_seconds": args.tensorboard_flush_seconds
            or float(cfg.get("tensorboard_flush_seconds", 10)),
            "reward_profile": environment.reward_profile,
            "map_distances": tuple(environment.map_pool_distances),
            "purge_step": (
                int(checkpoint.get("sampler_collected_batches", start_iteration)) * cfg["num_steps"]
                + 1
            )
            if args.resume
            else None,
        }
        iteration = start_iteration
        dropped = int(checkpoint.get("dropped_batches", 0)) if args.resume else 0
        learner_transitions = (
            int(
                checkpoint.get(
                    "learner_transitions", start_iteration * cfg["num_envs"] * cfg["num_steps"]
                )
            )
            if args.resume
            else 0
        )
        attempts, consecutive_rejections = 0, 0
        # Retry control is deliberately outside the committed Agent. Rejected
        # packets cannot alter a saved optimizer/RNG/normalizer/learning-rate
        # cut, including when SIGTERM arrives before the next accepted batch.
        maximum_rate = float(cfg.get("appo_max_learning_rate", 1e-2))
        minimum_rate = float(cfg.get("appo_min_learning_rate", 1e-5))
        attempt_rate: float | None = None
        attempt_rate_cap = maximum_rate
        kl_retries = 0
        start = previous_cycle = last_save = time.perf_counter()
        cycles: list[float] = []
        learner_times: list[float] = []
        last_export = None
        committed_packet: Packet | None = None
        committed_dropped = dropped
        saved_iteration = start_iteration

        def save_committed(packet: Packet) -> dict[str, Any]:
            payload = {
                "algorithm": "APPO",
                "iteration": iteration,
                "agent": serialization.to_state_dict(agent),
                "env_state": serialization.to_state_dict(packet.state),
                "actor_rng": packet.actor_rng,
                "env_runtime": packet.runtime,
                "env_config": environment.to_dict(),
                "env_initial_config": sampler_metadata["env_initial_config"],
                "training_config": cfg,
                "source_sha256": metadata["source_sha256"],
                "dropped_batches": committed_dropped,
                "sampler_collected_batches": packet.collected_batches,
                "learner_transitions": learner_transitions,
            }
            export_metadata = {
                **metadata,
                "iteration": iteration,
                "transitions": packet.collected_batches * cfg["num_envs"] * cfg["num_steps"],
                "environment_steps": packet.collected_batches * cfg["num_steps"],
                "env_runtime": packet.runtime,
            }
            status = save_training_snapshot(
                output,
                iteration,
                export_metadata["transitions"],
                None if args.benchmark else payload,
                lambda: save_policy_pair(
                    output,
                    export_metadata,
                    agent.train.params["actor"],
                    agent.actor_norm,
                    exploration_logstd(agent.train.params),
                    std=agent.train.params.get("std"),
                    critic_params=agent.train.params["critic"],
                    critic_moments=agent.critic_norm,
                ),
                keep_policy_history=bool(cfg.get("keep_policy_history", False)),
            )
            if status["status"] != "ok":
                raise RuntimeError(f"APPO policy export failed: {status}")
            return status

        try:
            with (
                TrainingLogger(output / "tensorboard", **options) as logger,
                (output / "training.jsonl").open("a") as log,
            ):
                logger.write_config(metadata)
                while iteration < cfg["iterations"]:
                    if shutdown_requested.is_set():
                        if committed_packet is None:
                            raise InterruptedError(
                                "APPO interrupted before accepting a new rollout"
                            )
                        break
                    if not failures.empty():
                        raise RuntimeError(failures.get())
                    try:
                        packet = packets.get(timeout=1)
                    except queue.Empty:
                        if not failures.empty():
                            raise RuntimeError(failures.get())
                        if not worker.is_alive():
                            raise RuntimeError("Sampler exited before training completed")
                        continue
                    if shutdown_requested.is_set():
                        if committed_packet is None:
                            raise InterruptedError(
                                "APPO interrupted before accepting a new rollout"
                            )
                        break
                    lag = iteration - int(jax.device_get(packet.batch.behavior_version))
                    if lag < 0 or lag > int(cfg.get("appo_max_policy_lag", 2)):
                        dropped += 1
                        consecutive_rejections += 1
                        if consecutive_rejections >= int(
                            cfg.get("appo_max_consecutive_rejections", 100)
                        ):
                            raise RuntimeError("APPO repeatedly received invalid rollout versions")
                        print(
                            json.dumps(
                                {
                                    "event": "invalid_rollout_version_discarded",
                                    "policy_lag": lag,
                                    "dropped_batches": dropped,
                                }
                            ),
                            flush=True,
                        )
                        continue
                    begin = time.perf_counter()
                    with jax.default_device(device):
                        learning_batch = staging.stage(packet.batch, iteration)
                        if learning_batch is None:
                            raise RuntimeError("Version-safe fresh rollout failed APPO staging")
                        learning_agent = (
                            agent
                            if attempt_rate is None
                            else agent.replace(lr=jnp.asarray(attempt_rate, agent.lr.dtype))
                        )
                        next_agent, learner_metrics = learn(
                            learning_agent,
                            learning_batch,
                            jnp.asarray(iteration, jnp.int32),
                            jnp.asarray(attempt_rate_cap, agent.lr.dtype),
                        )
                        host = jax.device_get({**packet.metrics, **learner_metrics})
                    learner_seconds = time.perf_counter() - begin
                    attempts += 1
                    if not bool(host["appo_accepted"]):
                        dropped += 1
                        consecutive_rejections += 1
                        if bool(host.get("appo_dropped_update_kl", False)):
                            # A bounded cap prevents minibatch adaptation from
                            # immediately increasing back to the rejected rate.
                            # At the floor, repeated failure still reaches the
                            # common consecutive-rejection limit below.
                            attempted = min(float(learning_agent.lr), attempt_rate_cap)
                            attempt_rate_cap = max(
                                minimum_rate,
                                min(attempted / 2, float(host["appo_retry_learning_rate"])),
                            )
                            attempt_rate = attempt_rate_cap
                            kl_retries += 1
                        print(
                            json.dumps(
                                {
                                    "event": "learner_batch_rejected",
                                    "policy_lag": lag,
                                    "retry_learning_rate": attempt_rate,
                                    "retry_learning_rate_cap": attempt_rate_cap,
                                    "diagnostics": {
                                        k: float(v)
                                        for k, v in host.items()
                                        if k.startswith("appo_")
                                    },
                                }
                            ),
                            flush=True,
                        )
                        if consecutive_rejections >= int(
                            cfg.get("appo_max_consecutive_rejections", 100)
                        ):
                            raise RuntimeError(
                                "APPO repeatedly rejected batches; inspect lag/KL/normalization"
                            )
                        continue
                    agent = next_agent
                    host["appo_kl_retries"] = kl_retries
                    attempt_rate = None
                    attempt_rate_cap = maximum_rate
                    kl_retries = 0
                    learner_transitions += int(learning_batch.transitions.rewards.size)
                    host.update(
                        appo_replay_active_segments=staging.active_count,
                        appo_replay_pruned_stale=staging.dropped_stale,
                        appo_replay_pruned_future=staging.dropped_future,
                        appo_replay_evicted_capacity=staging.evicted_capacity,
                        appo_learner_transitions=learner_transitions,
                    )
                    consecutive_rejections = 0
                    iteration += 1
                    committed_packet = packet
                    committed_dropped = dropped
                    snapshots.publish(agent.train.params, iteration)
                    now = time.perf_counter()
                    cycle = now - previous_cycle
                    previous_cycle = now
                    cycles.append(cycle)
                    learner_times.append(learner_seconds)
                    record = training_record(
                        host,
                        cfg,
                        environment,
                        iteration,
                        now - start,
                        cycle,
                        learner_seconds,
                        packet,
                        start_iteration,
                        dropped,
                    )
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    logger.log_update(
                        record,
                        host["reward_components"],
                        final=iteration == cfg["iterations"] or shutdown_requested.is_set(),
                    )
                    print(json.dumps(record), flush=True)
                    due = (
                        iteration == start_iteration + 1
                        or iteration == cfg["iterations"]
                        or iteration % int(cfg.get("save_interval", 250)) == 0
                        or now - last_save >= float(cfg.get("save_seconds", 120))
                        or shutdown_requested.is_set()
                    )
                    if due:
                        last_export = save_committed(packet)
                        saved_iteration = iteration
                        last_save = time.perf_counter()
                    if shutdown_requested.is_set():
                        break
                if committed_packet is not None and saved_iteration != iteration:
                    # A stop received during queue wait or a rejected batch
                    # commits the last accepted learner/sampler pair, never
                    # the newer rejected or in-flight actor state.
                    last_export = save_committed(committed_packet)
        finally:
            stop.set()
            worker.join(timeout=30)
        if not failures.empty():
            raise RuntimeError(failures.get())
        assert committed_packet is not None
        packet = committed_packet
        dropped = committed_dropped
        result = {
            **metadata,
            "completed": iteration >= cfg["iterations"],
            "interrupted": shutdown_requested.is_set(),
            "iterations": iteration,
            "transitions": packet.collected_batches * cfg["num_envs"] * cfg["num_steps"],
            "environment_steps": packet.collected_batches * cfg["num_steps"],
            "wall_seconds": time.perf_counter() - start,
            "learner_attempts": attempts,
            "dropped_batches": dropped,
            "policy_export": last_export,
            "steady_update_seconds": float(np.median(cycles[5:] or cycles)),
            "steady_learner_seconds": float(np.median(learner_times[5:] or learner_times)),
            "steady_samples_per_second": cfg["num_envs"]
            * cfg["num_steps"]
            / float(np.median(cycles[5:] or cycles)),
            "sampler_stopped": not worker.is_alive(),
        }
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        if worker.is_alive():
            raise RuntimeError("Sampler did not stop cleanly")

    finally:
        stop.set()
        worker.join(timeout=30)
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
