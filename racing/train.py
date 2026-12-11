"""Train PPO, true-physics BPTT, JAX SuperTrack and SuperMimic on one MDP."""

import argparse
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from racing.config import actor_learning_rate, load_config
from racing.dynamics import CrazyfliePhysics
from racing.experiment import (
    file_sha,
    make_collector,
    package_versions,
    prepare_shared,
    replay_prefix,
    save_checkpoint,
    source_hashes,
    tree_sha,
    write_json,
)
from racing.ppo import PPO, initialize_value
from racing.reference import load_reference
from racing.replay import add_transition, create_replay, sample_starts, sample_windows
from racing.task import RacingTask
from racing.world_model import LearnedDynamics

METHODS = ("ppo", "bptt", "supertrack", "supermimic")


def require_docker_gpu(cpu_smoke: bool = False) -> None:
    if not Path("/.dockerenv").is_file():
        raise RuntimeError("Use racing/run.sh; host-side training is not supported")
    if not cpu_smoke and not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("Formal comparisons require a GPU; --cpu-smoke is explicit")


def warmup_model(cfg, model, state, prefix, key):
    """Replay the official 32 collection + 300 online WM-only initialization schedule."""
    replay = create_replay(cfg.replay_steps, cfg.num_envs)

    def step(carry, item):
        state, replay, key = carry
        i, tr = item
        replay = add_transition(replay, tr)
        state = model.update_stats(state, tr.x, tr.u, tr.x1)
        key, fit_key = jax.random.split(key)

        def update(state):
            def fit_one(state, key):
                batch = sample_windows(replay, key, cfg.wm_batch, cfg.wm_window)
                return model.fit(state, batch)

            state, stats = jax.lax.scan(fit_one, state, jax.random.split(fit_key, cfg.wm_updates))
            return state, stats["wm_loss"].mean()

        state, loss = jax.lax.cond(
            i >= cfg.warmup_steps, update, lambda state: (state, jnp.array(0.0, jnp.float32)), state
        )
        return (state, replay, key), loss

    (state, replay, key), losses = jax.lax.scan(
        step, (state, replay, key), (jnp.arange(cfg.warmup_steps + cfg.wm_only_steps), prefix)
    )
    return state, replay, key, losses


def make_model_updates(cfg, model):
    def update(state, replay, transitions, key):
        state = model.update_stats(state, transitions.x, transitions.u, transitions.x1)

        def one(state, key):
            return model.fit(state, sample_windows(replay, key, cfg.wm_batch, cfg.wm_window))

        state, metrics = jax.lax.scan(one, state, jax.random.split(key, cfg.wm_updates))
        return state, jax.tree.map(lambda x: x.mean(), metrics)

    return jax.jit(update)


def finite_scalar(value) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise FloatingPointError(
            "Nonfinite learning metric; result is not a successful completed run"
        )
    return value


def run(cfg, method: str, output: Path, shared_dir: Path, cpu_smoke: bool = False):
    require_docker_gpu(cpu_smoke)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir(parents=True)
    started = time.perf_counter()
    physics = CrazyfliePhysics(cfg.drone, dt=cfg.dt, substeps=cfg.substeps)
    task = RacingTask(cfg, load_reference(cfg.reference), physics)
    shared_started = time.perf_counter()
    shared = prepare_shared(cfg, task, shared_dir)
    shared_call_seconds = time.perf_counter() - shared_started
    shared_preparation_seconds = shared.get(
        "preparation_seconds", shared["compilation_seconds"] + shared["collection_seconds"]
    )
    actor, norm = shared["initial_actor"], shared["norm"]
    value = initialize_value(cfg, jax.random.PRNGKey(cfg.seed + 1))
    env, key = shared["env"], shared["collection_key"]
    replay = jax.jit(lambda prefix: replay_prefix(cfg, prefix))(shared["prefix"])
    wm, model = None, None
    metadata = {
        "status": "initializing",
        "method": method,
        "config": cfg.dictionary(),
        "jax_devices": [str(device) for device in jax.devices()],
        "versions": package_versions(),
        "physics": physics.metadata(),
        "source_sha256": source_hashes(),
        "reference_sha256": file_sha(cfg.reference),
        "shared_file_sha256": file_sha(shared_dir / "shared.pkl"),
        "actor_initial_hash": tree_sha(actor.params),
        "observation_norm_hash": tree_sha(norm),
        "prefix_hash": shared["prefix_hash"],
        "eval_initial_hash": shared["eval_initial_hash"],
        "warmup_interactions": shared["warmup_transitions"],
        "shared_prefix_collection_seconds_charged": shared["collection_seconds"],
        "shared_prefix_compile_seconds_charged": shared["compilation_seconds"],
        "shared_prefix_preparation_seconds_charged": shared_preparation_seconds,
        "shared_file_prepare_or_load_seconds_actual": shared_call_seconds,
        "input_normalizer": "frozen identical moments from the shared untrained-policy prefix",
        "initialization": "all actor weights identical; no teacher or external pretrained weights",
        "optimizer": (
            "Adam with global gradient clipping, common policy LR; "
            "not the official Muon configuration"
        ),
        "actor_learning_rate": {
            "schedule": "constant" if cfg.actor_lr_final is None else "cosine",
            "initial": cfg.actor_lr,
            "final": cfg.actor_lr if cfg.actor_lr_final is None else cfg.actor_lr_final,
            "clock": "outer collection iterations; one scale for all PPO minibatches",
            "implementation": "scale Adam updates, preserving moments and checkpoint structure",
        },
        "budget_definition": (
            "Equal collected real transitions. BPTT privileged differentiated physics queries "
            "and rematerialization are additional, separately counted costs; "
            "not equal simulator-query budgets."
        ),
        "cpu_smoke": cpu_smoke,
        "timing": {},
    }
    write_json(output / "metadata.json", metadata)
    if method in ("supertrack", "supermimic"):
        model = LearnedDynamics(
            cfg, physics, "acceleration" if method == "supertrack" else "increment"
        )
        wm = model.init(jax.random.PRNGKey(cfg.seed + 2))
        warm = jax.jit(lambda state, prefix, key: warmup_model(cfg, model, state, prefix, key))
        before = time.perf_counter()
        executable = warm.lower(wm, shared["prefix"], jax.random.PRNGKey(cfg.seed + 3)).compile()
        metadata["timing"]["wm_warmup_compile_seconds"] = time.perf_counter() - before
        before = time.perf_counter()
        wm, replay, unused_key, losses = executable(
            wm, shared["prefix"], jax.random.PRNGKey(cfg.seed + 3)
        )
        jax.block_until_ready(wm.params)
        metadata["timing"]["wm_warmup_seconds"] = time.perf_counter() - before
        metadata["warmup_final_wm_loss"] = finite_scalar(losses[-1])
        model_update = make_model_updates(cfg, model)
    if method == "ppo":
        learner = PPO(cfg, task)
        actor_update = jax.jit(learner.update)
    else:
        from racing.differentiable import DifferentiableLearner

        learner = DifferentiableLearner(cfg, task, method, model=model)
        actor_update = jax.jit(learner.update)
    collect = make_collector(cfg, task, cfg.collect_steps)
    # Compile each operation without executing a disposable training update.
    before = time.perf_counter()
    collect_executable = collect.lower(env, replay, actor.params, norm, key).compile()
    metadata["timing"]["collection_compile_seconds"] = time.perf_counter() - before
    metadata.update(
        status="training", warmup_model_updates=cfg.wm_only_steps * cfg.wm_updates if model else 0
    )
    # Replace cache/create-dependent shared I/O with the same measured prefix
    # preparation cost for every method; keep each method's own WM/JIT/setup cost.
    charged_initialization = (
        time.perf_counter() - started - shared_call_seconds + shared_preparation_seconds
    )
    metadata["timing"]["charged_initialization_seconds"] = charged_initialization
    write_json(output / "metadata.json", metadata)
    records = []
    collection_seconds, update_seconds, compile_seconds = 0.0, 0.0, 0.0
    training_started = time.perf_counter()
    actor_exec, model_exec = None, None
    for iteration in range(1, cfg.iterations + 1):
        learning_rate = actor_learning_rate(cfg, iteration)
        learning_rate_scale = jnp.asarray(learning_rate / cfg.actor_lr, dtype=jnp.float32)
        before = time.perf_counter()
        env, replay, key, rollout = collect_executable(env, replay, actor.params, norm, key)
        jax.block_until_ready(env.x)
        collection_seconds += time.perf_counter() - before
        key, wm_key, starts_key, policy_key = jax.random.split(key, 4)
        stats = {}
        if model:
            if model_exec is None:
                before = time.perf_counter()
                model_exec = model_update.lower(wm, replay, rollout["transition"], wm_key).compile()
                compile_seconds += time.perf_counter() - before
            before = time.perf_counter()
            wm, wm_stats = model_exec(wm, replay, rollout["transition"], wm_key)
            jax.block_until_ready(wm.params)
            update_seconds += time.perf_counter() - before
            stats.update(wm_stats)
        if method == "ppo":
            arguments = (actor, value, norm, rollout, policy_key, learning_rate_scale)
        else:
            starts = sample_starts(replay, starts_key, cfg.actor_batch)
            arguments = (actor, value, norm, wm, starts, policy_key, learning_rate_scale)
        if actor_exec is None:
            before = time.perf_counter()
            actor_exec = actor_update.lower(*arguments).compile()
            compile_seconds += time.perf_counter() - before
        before = time.perf_counter()
        actor, value, actor_stats = actor_exec(*arguments)
        jax.block_until_ready(actor.params)
        update_seconds += time.perf_counter() - before
        stats.update(actor_stats)
        stats = {name: finite_scalar(value) for name, value in stats.items()}
        transitions = shared["warmup_transitions"] + iteration * cfg.collect_steps * cfg.num_envs
        record = {
            "iteration": iteration,
            "real_transitions": transitions,
            "training_wall_seconds": time.perf_counter() - training_started,
            "charged_training_seconds": charged_initialization
            + time.perf_counter()
            - training_started,
            "collection_seconds": collection_seconds,
            "update_seconds": update_seconds,
            "compile_seconds": compile_seconds,
            "actor_learning_rate": learning_rate,
            "collect_reward": finite_scalar(rollout["reward"].mean()),
            "collect_position_m": finite_scalar(rollout["pos_error"].mean()),
            "collect_termination_fraction": finite_scalar(rollout["terminated"].mean()),
            **stats,
        }
        records.append(record)
        if iteration == 1 or iteration % 16 == 0:
            print(json.dumps(record), flush=True)
        if (cfg.save_every > 0 and iteration % cfg.save_every == 0) or iteration == cfg.iterations:
            payload = {
                "method": method,
                "config": cfg.dictionary(),
                "actor": actor,
                "value": value,
                "norm": norm,
                "wm": wm,
                "iteration": iteration,
                "real_transitions": transitions,
                "eval_initial_hash": shared["eval_initial_hash"],
                "training_wall_seconds": record["training_wall_seconds"],
            }
            if cfg.save_every > 0:
                save_checkpoint(output / f"checkpoint_{iteration:06d}.pkl", payload)
            save_checkpoint(output / "last.pkl", payload)
            write_json(output / "curve.json", records)
    metadata.update(
        status="complete",
        final_iteration=cfg.iterations,
        real_transitions=transitions,
        final_actor_hash=tree_sha(actor.params),
        checkpoint_sha256=file_sha(output / "last.pkl"),
    )
    metadata["timing"].update(
        compilation_seconds=compile_seconds,
        collection_seconds=collection_seconds,
        update_seconds=update_seconds,
        main_loop_wall_seconds=time.perf_counter() - training_started,
        worker_wall_seconds=time.perf_counter() - started,
        charged_total_training_seconds=charged_initialization
        + time.perf_counter()
        - training_started,
    )
    metadata["costs"] = {
        "online_collected_physical_control_steps": transitions,
        "differentiated_physics_forward_control_steps": cfg.iterations
        * cfg.actor_batch
        * cfg.horizon
        if method == "bptt"
        else 0,
        "differentiated_physics_rematerialized_control_steps": cfg.iterations
        * cfg.actor_batch
        * cfg.horizon
        if method == "bptt"
        else 0,
        "wm_replay_transition_slots": (cfg.wm_only_steps + cfg.iterations)
        * cfg.wm_updates
        * cfg.wm_batch
        * cfg.wm_window
        if model
        else 0,
        "model_imagined_transition_slots": cfg.iterations * cfg.actor_batch * cfg.horizon
        if model
        else 0,
        "ppo_sample_reuses": cfg.iterations * cfg.collect_steps * cfg.num_envs * cfg.ppo_epochs
        if method == "ppo"
        else 0,
    }
    write_json(output / "metadata.json", metadata)
    print(
        json.dumps(
            {
                "method": method,
                "status": "complete",
                "real_transitions": transitions,
                "output": str(output),
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--config", help="Defaults to racing/configs/<method>.toml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shared", type=Path, default=Path("outputs/racing/reproduce/shared"))
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(
        args.config or f"racing/configs/{args.method}.toml",
        iterations=args.iterations,
        num_envs=args.num_envs,
        horizon=args.horizon,
    )
    try:
        run(cfg, args.method, args.output, args.shared, args.cpu_smoke)
    except BaseException as error:
        metadata_path = args.output / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("status") != "complete":
                metadata.update(status="failed", error_type=type(error).__name__, error=str(error))
                write_json(metadata_path, metadata)
        raise


if __name__ == "__main__":
    main()
