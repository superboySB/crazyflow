"""Thread, packet ownership and committed-resume checks without drone compilation."""

from __future__ import annotations

import dataclasses
import json
import queue
import signal
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import serialization, struct

from crazyflow.tof import runtime
from crazyflow.tof.appo import APPOBatch
from crazyflow.tof.config import EnvConfig
from crazyflow.tof.policy import Moments
from crazyflow.tof.train import Transition

if TYPE_CHECKING:
    from pathlib import Path

_TRAINING_RECORD = runtime.training_record


@struct.dataclass
class ToyTrain:
    """Minimal immutable optimizer state for host orchestration tests."""

    params: Any
    step: jax.Array


@struct.dataclass
class ToyAgent:
    """Separate actor moments and learner RNG without compiling a network."""

    train: ToyTrain
    actor_norm: Moments
    critic_norm: Moments
    rng: jax.Array
    lr: jax.Array


@struct.dataclass
class ToyState:
    """An independently advancing simulator state and environment RNG."""

    counter: jax.Array
    key: jax.Array


def test_published_snapshot_keeps_complete_old_weights_alive() -> None:
    initial = {"weights": jnp.arange(4.0)}
    snapshots = runtime.SnapshotStore(initial, 0)
    held, version = snapshots.read()
    snapshots.publish({"weights": initial["weights"] + 1}, 1)
    assert version == 0
    np.testing.assert_array_equal(held["weights"], np.arange(4))
    current, version = snapshots.read()
    assert version == 1
    np.testing.assert_array_equal(current["weights"], np.arange(4) + 1)


def test_snapshot_publication_never_tears_weights_and_version() -> None:
    snapshots = runtime.SnapshotStore({"version": 0, "weights": (0,) * 8}, 0)
    finished = threading.Event()
    errors = []

    def publisher() -> None:
        for version in range(1, 10001):
            snapshots.publish({"version": version, "weights": (version,) * 8}, version)
        finished.set()

    worker = threading.Thread(target=publisher)
    worker.start()
    while not finished.is_set():
        params, version = snapshots.read()
        if params["version"] != version or params["weights"] != (version,) * 8:
            errors.append((params, version))
    worker.join(timeout=2)
    assert not worker.is_alive() and not errors
    assert snapshots.read()[1] == 10000


def test_multiple_visible_gpus_are_rejected_before_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runtime, "_arguments", lambda: SimpleNamespace(resume=None, warm_start=None)
    )
    monkeypatch.setattr(runtime.jax, "devices", lambda: [SimpleNamespace(platform="gpu")] * 2)
    with pytest.raises(ValueError, match="exactly one visible GPU"):
        runtime.main()


def test_collector_keeps_behavior_features_and_packs_the_exact_final_bootstrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = ToyAgent(
        ToyTrain({"std": jnp.array([0.1, 0.2, 0.3, 0.4])}, jnp.array(0)),
        Moments.create(2),
        Moments.create(3),
        jax.random.PRNGKey(42),
        jnp.array(5e-4),
    )
    obs = jnp.arange(12.0).reshape(3, 2, 2)
    next_features = jnp.arange(18.0).reshape(3, 2, 3)
    transitions = Transition(
        obs,
        next_features + 100,
        jnp.zeros((3, 2, 4)),
        jnp.zeros((3, 2)),
        jnp.zeros((3, 2)),
        jnp.zeros((3, 2)),
        jnp.zeros((3, 2), bool),
        jnp.zeros((3, 2)),
        jnp.zeros((3, 2, 4)),
        next_features,
        jnp.zeros((3, 2), bool),
    )
    actor_norm = agent.actor_norm.update(obs)
    critic_norm = agent.critic_norm.update(next_features)
    collected = SimpleNamespace(
        transitions=transitions,
        state=jnp.array(17),
        rng=jax.random.PRNGKey(91),
        actor_norm=actor_norm,
        critic_norm=critic_norm,
        episode_stats=jnp.zeros((3, 8)),
        reward_components=jnp.zeros((3, 1)),
        level_stats=jnp.zeros((3, 1, 5)),
        diagnostics=jnp.zeros((3, len(runtime.ROLLOUT_DIAGNOSTIC_NAMES))),
    )
    monkeypatch.setattr(runtime, "make_rollout", lambda *args: lambda *inputs: collected)
    collect = runtime.make_collector(None, None, None, {})
    batch, state, key, _ = collect(agent, jnp.array(0), jnp.array(7))
    np.testing.assert_array_equal(batch.transitions.obs, obs)
    np.testing.assert_array_equal(batch.transitions.next_critic_obs, next_features[-1:])
    np.testing.assert_allclose(jnp.exp(batch.behavior_logstd), [0.1, 0.2, 0.3, 0.4])
    assert int(batch.behavior_version) == 7 and int(state) == 17
    assert int(batch.actor_norm.count) == 0 and int(batch.next_actor_norm.count) == 6
    assert int(batch.critic_norm.count) == 0 and int(batch.next_critic_norm.count) == 6
    np.testing.assert_array_equal(key, collected.rng)


@pytest.fixture
def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Run the actual thread/queue/checkpoint orchestration with tiny owned arrays."""
    state = SimpleNamespace(
        output=tmp_path / "run",
        iterations=3,
        resume=None,
        collector_inputs=[],
        collector_outputs={},
        learner_inputs=[],
        learner_batches=[],
        learner_controls=[],
        logged_records=[],
        consumed=[],
        packets=[],
        queues=[],
        errors=[],
        block_learner=False,
        fail_after=None,
        learner_started=threading.Event(),
        release_learner=threading.Event(),
        backpressured=threading.Event(),
        sampler_failed=threading.Event(),
        external_mass=0.0434,
        constructed_configs=[],
        logger_failure=False,
    )
    environment = EnvConfig(
        map_mode="fixed_pool",
        enable_difficulty_curriculum=False,
        num_maps=1,
        map_pool_distances=(1.5,),
        maps_per_level=1,
        model_params_path="identified-plant.toml",
    )
    cfg = {
        "num_envs": 1,
        "num_steps": 1,
        "iterations": 3,
        "seed": 42,
        "appo_queue_size": 1,
        "appo_max_policy_lag": 20,
        "ppo_variant": "rsl_reference",
        "normalization_timing": "online",
        "save_interval": 1,
        "tensorboard": False,
    }
    state.cfg = cfg

    class FakeEnv:
        def __init__(self, config: EnvConfig, num_envs: int, device: str) -> None:
            self.config = config
            self.mass = config.model_params["mass"] if config.model_params else state.external_mass
            state.constructed_configs.append(config)

        def reset(self, key: jax.Array) -> ToyState:
            return ToyState(jnp.array(0), key)

        def effective_config(self) -> dict:
            return dataclasses.replace(
                self.config, model_params_path=None, model_params={"mass": self.mass}
            ).to_dict()

        def runtime_state(self) -> dict:
            return {
                "generation": 0,
                "active_map": 0,
                "map_changes": [],
                "config": self.effective_config(),
            }

        def restore_runtime(self, values: dict) -> None:
            assert values["generation"] == 0

    class Logger:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> Logger:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def write_config(self, metadata: dict) -> None:
            if state.logger_failure:
                raise RuntimeError("synthetic logger failure")

        def log_update(self, *args: Any, **kwargs: Any) -> None:
            state.logged_records.append(dict(args[0]))

    class RecordingQueue(queue.Queue):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            state.queues.append(self)

        def put(self, item: Any, block: bool = True, timeout: float | None = None) -> None:
            if isinstance(item, runtime.Packet):
                state.packets.append(item)
            try:
                super().put(item, block, timeout)
            except queue.Full:
                state.backpressured.set()
                raise

    def make_agent(*args: Any) -> tuple:
        agent = ToyAgent(
            ToyTrain(
                {
                    "actor": {"weight": jnp.array(0.0)},
                    "critic": {"weight": jnp.array(0.0)},
                    "std": jnp.ones(4),
                },
                jnp.array(0),
            ),
            Moments.create(2),
            Moments.create(3),
            jax.random.PRNGKey(42),
            jnp.array(5e-4),
        )
        return agent, None, None

    def make_collector(*args: Any) -> Any:
        def collect(agent: ToyAgent, env_state: ToyState, version: jax.Array) -> tuple:
            if state.fail_after is not None and len(state.collector_inputs) >= state.fail_after:
                state.sampler_failed.set()
                raise RuntimeError("synthetic sampler failure")
            state.collector_inputs.append((np.asarray(agent.rng).copy(), int(version)))
            marker = int(env_state.counter) + 1
            next_rng, _ = jax.random.split(agent.rng)
            next_key, _ = jax.random.split(env_state.key)
            actor_norm = agent.actor_norm.update(jnp.full((1, 2), float(marker)))
            critic_norm = agent.critic_norm.update(jnp.full((1, 3), float(marker)))
            transition = Transition(
                jnp.full((1, 1, 2), marker),
                jnp.full((1, 1, 3), marker),
                jnp.zeros((1, 1, 4)),
                jnp.zeros((1, 1)),
                jnp.zeros((1, 1)),
                jnp.full((1, 1), marker),
                jnp.zeros((1, 1), bool),
                jnp.zeros((1, 1)),
                jnp.zeros((1, 1, 4)),
                jnp.full((1, 1, 3), marker),
                jnp.zeros((1, 1), bool),
            )
            batch = APPOBatch(
                transition,
                jnp.zeros(4),
                version,
                agent.actor_norm,
                agent.critic_norm,
                actor_norm,
                critic_norm,
            )
            next_state = env_state.replace(counter=jnp.array(marker), key=next_key)
            state.collector_outputs[marker] = (next_state, next_rng, actor_norm)
            return (
                batch,
                next_state,
                next_rng,
                {
                    "reward_components": jnp.zeros(
                        len(runtime.reward_names(environment.reward_profile))
                    ),
                    "episode_stats": jnp.array([1, 0, 0, 0, 1, 0, 0, 0]),
                    "level_stats": jnp.zeros((1, 5)),
                },
            )

        return collect

    def make_learner(*args: Any) -> Any:
        def learn(
            agent: ToyAgent,
            batch: APPOBatch,
            version: jax.Array,
            learning_rate_cap: jax.Array | None = None,
        ) -> tuple:
            state.learner_inputs.append(np.asarray(agent.rng).copy())
            state.learner_controls.append((float(agent.lr), float(learning_rate_cap), int(version)))
            state.learner_batches.append(
                {
                    "shape": batch.transitions.rewards.shape,
                    "markers": np.asarray(batch.transitions.rewards).copy(),
                    "versions": np.asarray(batch.behavior_version).copy(),
                    "actor_norm_count": float(batch.next_actor_norm.count),
                    "critic_norm_count": float(batch.next_critic_norm.count),
                    "learner_version": int(version),
                }
            )
            state.learner_started.set()
            if state.block_learner:
                assert state.release_learner.wait(timeout=5), "Test failed to release learner"
            if state.fail_after is not None:
                assert state.sampler_failed.wait(timeout=5)
            marker = int(batch.transitions.rewards[0, -1])
            state.consumed.append(marker)
            key, _ = jax.random.split(agent.rng)
            return agent.replace(
                train=agent.train.replace(step=agent.train.step + 1),
                rng=key,
                actor_norm=batch.next_actor_norm,
                critic_norm=batch.next_critic_norm,
            ), {
                "appo_accepted": jnp.array(True),
                "appo_policy_lag": version - jnp.min(batch.behavior_version),
                "appo_learner_batch_size": jnp.asarray(batch.transitions.rewards.size),
                "losses": jnp.zeros(4),
                "lr": agent.lr,
                "action_std": jnp.array(1.0),
                "minimum_action_std": jnp.array(1.0),
                "action_std_channels": jnp.ones(4),
            }

        return learn

    def arguments() -> SimpleNamespace:
        return SimpleNamespace(
            config="unused.yaml",
            output=str(state.output),
            num_envs=None,
            num_steps=None,
            iterations=state.iterations,
            seed=None,
            resume=state.resume,
            warm_start=None,
            smoke=False,
            benchmark=False,
            no_tensorboard=True,
            tensorboard_interval=None,
            tensorboard_seconds=None,
            tensorboard_flush_seconds=None,
        )

    monkeypatch.setattr(runtime, "_arguments", arguments)
    monkeypatch.setattr(
        runtime,
        "load_config",
        lambda path: {"environment": environment.to_dict(), "training": cfg.copy()},
    )
    monkeypatch.setattr("crazyflow.tof.env.ToFEnv", FakeEnv)
    monkeypatch.setattr(runtime, "make_agent", make_agent)
    monkeypatch.setattr(runtime, "make_collector", make_collector)
    monkeypatch.setattr(runtime, "make_learner", make_learner)
    monkeypatch.setattr(runtime, "TrainingLogger", Logger)
    monkeypatch.setattr(runtime, "source_hash", lambda: "synthetic-test-source")
    monkeypatch.setattr(runtime, "save_policy_pair", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        runtime,
        "training_record",
        lambda host, cfg, env, iteration, *args: {
            "iteration": iteration,
            "environment_steps": iteration * cfg["num_steps"],
            "transitions": iteration * cfg["num_steps"] * cfg["num_envs"],
        },
    )
    monkeypatch.setattr(runtime.queue, "Queue", RecordingQueue)
    yield state
    state.release_learner.set()
    assert not any(
        thread.name == "appo-sampler" and thread.is_alive() for thread in threading.enumerate()
    ), "Runtime leaked its sampler thread"


def test_bounded_queue_applies_backpressure_and_retains_packet_ownership(harness: Any) -> None:
    harness.block_learner = True

    def run_main() -> None:
        try:
            runtime.main()
        except BaseException as error:
            harness.errors.append(error)

    worker = threading.Thread(target=run_main)
    worker.start()
    try:
        assert harness.learner_started.wait(timeout=5)
        assert harness.backpressured.wait(timeout=5)
        assert len(harness.collector_inputs) == 3  # consumed + one queued + one waiting to enqueue
        first = harness.packets[0]
        np.testing.assert_array_equal(first.batch.transitions.rewards, [[1]])
        assert int(first.state.counter) == 1
        with pytest.raises(dataclasses.FrozenInstanceError):
            first.state = None
    finally:
        harness.release_learner.set()
        worker.join(timeout=5)
    assert not worker.is_alive() and not harness.errors
    np.testing.assert_array_equal(first.batch.transitions.rewards, [[1]])
    assert json.loads((harness.output / "result.json").read_text())["sampler_stopped"]


def test_non_appo_algorithm_is_rejected_before_sampling(harness: Any) -> None:
    harness.cfg["algorithm"] = "PPO"
    with pytest.raises(ValueError, match="training.algorithm: APPO"):
        runtime.main()
    assert not harness.collector_inputs


def test_checkpoint_and_resume_use_the_consumed_sampler_cut(harness: Any) -> None:
    runtime.main()
    checkpoint_path = harness.output / "checkpoint.msgpack"
    checkpoint = serialization.msgpack_restore(checkpoint_path.read_bytes())
    marker = harness.consumed[-1]
    committed_state, actor_rng, moments = harness.collector_outputs[marker]
    assert checkpoint["algorithm"] == "APPO" and checkpoint["iteration"] == 3
    assert int(checkpoint["env_state"]["counter"]) == marker
    np.testing.assert_array_equal(checkpoint["actor_rng"], actor_rng)
    np.testing.assert_array_equal(checkpoint["env_state"]["key"], committed_state.key)
    assert checkpoint["agent"]["actor_norm"]["count"] == int(moments.count)
    assert len(harness.collector_inputs) > len(harness.consumed)
    before = len(harness.collector_inputs)
    learner_before = len(harness.learner_inputs)
    harness.external_mass = 0.9  # Editing a later TOML must not change the saved physical plant.
    harness.resume, harness.iterations = str(checkpoint_path), 5
    runtime.main()
    np.testing.assert_array_equal(harness.collector_inputs[before][0], checkpoint["actor_rng"])
    assert harness.collector_inputs[before][1] == 3
    np.testing.assert_array_equal(
        harness.learner_inputs[learner_before], checkpoint["agent"]["rng"]
    )
    assert harness.constructed_configs[-1].model_params_path is None
    assert harness.constructed_configs[-1].model_params["mass"] == 0.0434
    final = serialization.msgpack_restore(checkpoint_path.read_bytes())
    assert final["iteration"] == 5


def test_two_segment_replay_commits_latest_cut_and_counts_only_new_interactions(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.cfg["appo_replay_segments"] = 2
    harness.cfg["appo_max_policy_lag"] = 2
    # Exercise the real public record mapper, not a test-only projection that
    # could accidentally count a merged replay batch as fresh interactions.
    monkeypatch.setattr(runtime, "training_record", _TRAINING_RECORD)
    runtime.main()
    assert [batch["shape"] for batch in harness.learner_batches] == [(1, 1), (1, 2), (1, 2)]
    for batch, markers in zip(harness.learner_batches, ([[1]], [[1, 2]], [[2, 3]]), strict=True):
        np.testing.assert_array_equal(batch["markers"], markers)
        assert batch["actor_norm_count"] == markers[0][-1]
        assert batch["critic_norm_count"] == markers[0][-1]
        versions = np.asarray(batch["versions"])
        assert versions.shape == (() if len(markers[0]) == 1 else (2,))
        lags = batch["learner_version"] - versions
        assert np.all((lags >= 0) & (lags <= 2))
    checkpoint_path = harness.output / "checkpoint.msgpack"
    checkpoint = serialization.msgpack_restore(checkpoint_path.read_bytes())
    assert checkpoint["iteration"] == 3
    assert checkpoint["learner_transitions"] == 5  # B + 2B + 2B, including replay.
    assert checkpoint["sampler_collected_batches"] == 3
    assert int(checkpoint["env_state"]["counter"]) == 3
    assert float(checkpoint["agent"]["actor_norm"]["count"]) == 3
    assert float(checkpoint["agent"]["critic_norm"]["count"]) == 3
    np.testing.assert_array_equal(checkpoint["actor_rng"], harness.collector_outputs[3][1])
    records = [
        json.loads(line) for line in (harness.output / "training.jsonl").read_text().splitlines()
    ]
    assert [record["environment_steps"] for record in records] == [1, 2, 3]
    assert [record["transitions"] for record in records] == [1, 2, 3]
    assert [record["appo_learner_transitions"] for record in records] == [1, 3, 5]
    assert sum(record["episodes"] for record in harness.logged_records) == 3
    # The saved cut resumes with an empty staging pool: its first new packet
    # forms B, then the second forms 2B. Older replay never advances moments.
    harness.resume, harness.iterations = str(checkpoint_path), 5
    runtime.main()
    assert [batch["shape"] for batch in harness.learner_batches[3:]] == [(1, 1), (1, 2)]
    assert int(harness.learner_batches[3]["versions"]) == 3
    final = serialization.msgpack_restore(checkpoint_path.read_bytes())
    assert final["learner_transitions"] == 8
    assert final["sampler_collected_batches"] == 5
    assert int(final["env_state"]["counter"]) == 5
    assert float(final["agent"]["actor_norm"]["count"]) == 5
    assert float(final["agent"]["critic_norm"]["count"]) == 5
    np.testing.assert_array_equal(final["agent"]["actor_norm"]["mean"], [3.0, 3.0])
    records = [
        json.loads(line) for line in (harness.output / "training.jsonl").read_text().splitlines()
    ]
    assert [record["environment_steps"] for record in records] == [1, 2, 3, 4, 5]
    assert [record["transitions"] for record in records] == [1, 2, 3, 4, 5]
    assert [record["appo_learner_transitions"] for record in records] == [1, 3, 5, 6, 8]
    assert sum(record["episodes"] for record in harness.logged_records) == 5


@pytest.mark.parametrize("name,value", [("num_envs", 2), ("num_steps", 2), ("seed", 43)])
def test_resume_rejects_changes_to_the_saved_algorithm_configuration(
    harness: Any, name: str, value: int
) -> None:
    runtime.main()
    harness.resume = str(harness.output / "checkpoint.msgpack")
    harness.iterations = 5
    harness.cfg[name] = value
    with pytest.raises(ValueError, match="same APPO algorithm configuration"):
        runtime.main()


def test_actor_noise_and_learner_shuffle_use_disjoint_rng_streams(harness: Any) -> None:
    runtime.main()
    assert not np.array_equal(harness.collector_inputs[0][0], harness.learner_inputs[0])


def test_sampler_failure_is_propagated_even_when_final_packet_was_already_queued(
    harness: Any,
) -> None:
    harness.iterations, harness.fail_after = 1, 1
    with pytest.raises(RuntimeError, match="synthetic sampler failure"):
        runtime.main()
    assert not (harness.output / "result.json").exists()


def test_failure_after_sampler_start_still_stops_the_thread(harness: Any) -> None:
    harness.logger_failure = True
    with pytest.raises(RuntimeError, match="synthetic logger failure"):
        runtime.main()


def _request_shutdown() -> None:
    handler = signal.getsignal(signal.SIGTERM)
    assert callable(handler)
    handler(signal.SIGTERM, None)


def test_shutdown_during_initialization_never_invents_a_committed_checkpoint(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_get = runtime.queue.Queue.get
    interrupted = False

    def get(self: queue.Queue, *args: Any, **kwargs: Any) -> Any:
        nonlocal interrupted
        if self is harness.queues[1] and not interrupted:
            interrupted = True
            _request_shutdown()
            raise queue.Empty
        return original_get(self, *args, **kwargs)

    monkeypatch.setattr(runtime.queue.Queue, "get", get)
    with pytest.raises(InterruptedError, match="before sampler initialization"):
        runtime.main()
    assert not harness.consumed
    assert not (harness.output / "checkpoint.msgpack").exists()
    assert not (harness.output / "result.json").exists()


def test_shutdown_during_queue_wait_saves_the_latest_accepted_cut(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.cfg.update(save_interval=100, save_seconds=1e9)
    original_get = runtime.queue.Queue.get
    interrupted = False

    def get(self: queue.Queue, *args: Any, **kwargs: Any) -> Any:
        nonlocal interrupted
        if self is harness.queues[0] and len(harness.consumed) == 2 and not interrupted:
            interrupted = True
            _request_shutdown()
            raise queue.Empty
        return original_get(self, *args, **kwargs)

    monkeypatch.setattr(runtime.queue.Queue, "get", get)
    runtime.main()
    checkpoint = serialization.msgpack_restore((harness.output / "checkpoint.msgpack").read_bytes())
    report = json.loads((harness.output / "result.json").read_text())
    assert report["interrupted"] and not report["completed"] and report["sampler_stopped"]
    assert len(harness.consumed) == checkpoint["iteration"] == report["iterations"] == 2
    assert report["transitions"] == checkpoint["sampler_collected_batches"] == 2
    assert int(checkpoint["env_state"]["counter"]) == 2
    assert float(checkpoint["agent"]["actor_norm"]["count"]) == 2
    np.testing.assert_array_equal(checkpoint["actor_rng"], harness.collector_outputs[2][1])
    assert report["policy_export"]["checkpoint_iteration"] == 2


@pytest.mark.parametrize("accepted_before_stop", [0, 2])
@pytest.mark.parametrize("kl_rejection", [False, True])
def test_shutdown_after_rejection_preserves_only_the_accepted_sampler_cut(
    harness: Any, monkeypatch: pytest.MonkeyPatch, accepted_before_stop: int, kl_rejection: bool
) -> None:
    harness.cfg.update(save_interval=100, save_seconds=1e9)
    original_make_learner = runtime.make_learner

    def make_learner(*args: Any) -> Any:
        original_learn = original_make_learner(*args)

        def learn(
            agent: ToyAgent,
            batch: APPOBatch,
            version: jax.Array,
            learning_rate_cap: jax.Array | None = None,
        ) -> tuple:
            if int(version) == accepted_before_stop:
                _request_shutdown()
                return agent, {
                    "appo_accepted": jnp.array(False),
                    "appo_policy_lag": version - batch.behavior_version,
                    "appo_dropped_update_kl": jnp.array(kl_rejection),
                    "appo_retry_learning_rate": agent.lr / 2,
                }
            return original_learn(agent, batch, version, learning_rate_cap)

        return learn

    monkeypatch.setattr(runtime, "make_learner", make_learner)
    if accepted_before_stop == 0:
        with pytest.raises(InterruptedError, match="before accepting a new rollout"):
            runtime.main()
        assert not (harness.output / "checkpoint.msgpack").exists()
        assert not (harness.output / "result.json").exists()
        return
    runtime.main()
    checkpoint_path = harness.output / "checkpoint.msgpack"
    checkpoint = serialization.msgpack_restore(checkpoint_path.read_bytes())
    report = json.loads((harness.output / "result.json").read_text())
    assert report["interrupted"] and not report["completed"] and report["sampler_stopped"]
    assert checkpoint["iteration"] == report["iterations"] == accepted_before_stop
    assert int(checkpoint["env_state"]["counter"]) == accepted_before_stop
    assert report["transitions"] == checkpoint["sampler_collected_batches"] == accepted_before_stop
    # The rejected packet is outside the saved actor cut and must not be
    # counted again as an earlier drop when it is recollected after resume.
    assert checkpoint["dropped_batches"] == report["dropped_batches"] == 0
    assert float(checkpoint["agent"]["actor_norm"]["count"]) == accepted_before_stop
    np.testing.assert_allclose(checkpoint["agent"]["lr"], 5e-4)
    np.testing.assert_array_equal(
        checkpoint["actor_rng"], harness.collector_outputs[accepted_before_stop][1]
    )
    monkeypatch.setattr(runtime, "make_learner", original_make_learner)
    harness.resume, harness.iterations = str(checkpoint_path), accepted_before_stop + 1
    runtime.main()
    resumed = serialization.msgpack_restore(checkpoint_path.read_bytes())
    assert resumed["iteration"] == resumed["sampler_collected_batches"] == accepted_before_stop + 1
    np.testing.assert_allclose(harness.learner_controls[-1][:2], [5e-4, 1e-2])


@pytest.mark.parametrize("intervening_rejection", ["nonfinite", "lag"])
def test_kl_retry_control_recovers_without_changing_the_committed_agent(
    harness: Any, monkeypatch: pytest.MonkeyPatch, intervening_rejection: str
) -> None:
    harness.iterations = 2
    original_factory = runtime.make_learner
    original_collector = runtime.make_collector
    seen = []

    def collector_factory(*args: Any) -> Any:
        collect = original_collector(*args)

        def collect_with_invalid_version(*args: Any) -> tuple:
            batch, *rest = collect(*args)
            if intervening_rejection == "lag" and int(batch.transitions.rewards[0, 0]) == 2:
                batch = batch.replace(behavior_version=jnp.array(1000))
            return (batch, *rest)

        return collect_with_invalid_version

    def factory(*args: Any) -> Any:
        learn = original_factory(*args)

        def controlled(agent: ToyAgent, batch: APPOBatch, version: jax.Array, cap: Any) -> tuple:
            seen.append((float(agent.lr), float(cap), int(version), np.asarray(agent.rng).copy()))
            kl_reject = len(seen) == 1
            other_reject = intervening_rejection == "nonfinite" and len(seen) == 2
            if kl_reject or other_reject:
                # Even a malicious returned candidate is never committed on a
                # rejection; only the explicit separate retry control is used.
                return agent.replace(lr=jnp.array(99.0), rng=jax.random.PRNGKey(999)), {
                    "appo_accepted": jnp.array(False),
                    "appo_dropped_update_kl": jnp.array(kl_reject),
                    "appo_dropped_nonfinite": jnp.array(other_reject),
                    "appo_retry_learning_rate": agent.lr / 2,
                }
            return learn(agent, batch, version, cap)

        return controlled

    monkeypatch.setattr(runtime, "make_learner", factory)
    monkeypatch.setattr(runtime, "make_collector", collector_factory)
    runtime.main()
    np.testing.assert_allclose(seen[0][:2], [5e-4, 1e-2])
    for current in seen[1:-1]:
        np.testing.assert_allclose(current[:2], [2.5e-4, 2.5e-4])
        assert current[2] == 0
        np.testing.assert_array_equal(current[3], seen[0][3])
    np.testing.assert_allclose(seen[-1][:2], [2.5e-4, 1e-2])
    assert seen[-1][2] == 1
    checkpoint = serialization.msgpack_restore((harness.output / "checkpoint.msgpack").read_bytes())
    assert checkpoint["iteration"] == 2 and int(checkpoint["agent"]["train"]["step"]) == 2
    assert checkpoint["dropped_batches"] == 2
    np.testing.assert_allclose(checkpoint["agent"]["lr"], 2.5e-4)
    expected = jnp.asarray(seen[0][3])
    for _ in range(2):
        expected, _ = jax.random.split(expected)
    np.testing.assert_array_equal(checkpoint["agent"]["rng"], expected)


def test_repeated_kl_rejection_at_minimum_rate_fails_instead_of_looping(
    harness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness.cfg.update(appo_min_learning_rate=5e-4, appo_max_consecutive_rejections=3)
    rates = []

    def factory(*args: Any) -> Any:
        def reject(agent: ToyAgent, batch: APPOBatch, version: Any, cap: Any) -> tuple:
            rates.append((float(agent.lr), float(cap)))
            return agent, {
                "appo_accepted": jnp.array(False),
                "appo_dropped_update_kl": jnp.array(True),
                "appo_retry_learning_rate": jnp.array(1e-6),
            }

        return reject

    monkeypatch.setattr(runtime, "make_learner", factory)
    with pytest.raises(RuntimeError, match="repeatedly rejected"):
        runtime.main()
    assert len(rates) == 3
    np.testing.assert_allclose(rates[1:], [[5e-4, 5e-4], [5e-4, 5e-4]])
    assert not (harness.output / "checkpoint.msgpack").exists()
