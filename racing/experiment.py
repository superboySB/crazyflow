"""Shared rollout collection, immutable initial data and local checkpoint records."""

import hashlib
import importlib.metadata
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from racing.config import Config
from racing.networks import actor_network, norm_init, norm_update
from racing.ppo import initialize_policy, sample_action
from racing.replay import add_transition, create_replay


def file_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_sha(tree) -> str:
    h = hashlib.sha256()
    for leaf in jax.tree.leaves(jax.device_get(tree)):
        array = np.asarray(leaf)
        h.update(str((array.shape, str(array.dtype))).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def write_json(path: str | Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(jax.device_get(payload), stream, protocol=5)
    temporary.replace(path)


def load_checkpoint(path):
    """Read only this benchmark's locally generated, trusted checkpoints."""
    with Path(path).open("rb") as stream:
        return jax.tree.map(
            lambda leaf: jnp.asarray(leaf) if isinstance(leaf, np.ndarray) else leaf,
            pickle.load(stream),
        )


def package_versions() -> dict:
    names = ("jax", "jaxlib", "flax", "optax", "numpy", "scipy", "mujoco", "matplotlib")
    return {name: importlib.metadata.version(name) for name in names}


def source_hashes() -> dict:
    paths = [
        *Path("racing").glob("*.py"),
        *Path("racing/configs").glob("*.toml"),
        *Path("crazyflow").rglob("*.py"),
        *Path("crazyflow").rglob("*.toml"),
    ]
    return {str(path): file_sha(path) for path in sorted(paths)}


def make_collector(cfg, task, steps: int):
    """Collect actual Crazyflow transitions; evaluator/WM cannot be substituted here."""
    network = actor_network(cfg)

    def collect(env, replay, params, norm, key):
        def step(carry, unused):
            env, replay, key = carry
            key, action_key, reset_key = jax.random.split(key, 3)
            obs = task.features(env.x, env.f, env.prev_a)
            a, z, logp = sample_action(network, params, norm, obs, action_key)
            after_reset, tr = task.step(env, a, reset_key)
            replay = add_transition(replay, tr)
            row = {
                "obs": obs,
                "next_obs": task.features(tr.x1, tr.f1, a),
                "z": z,
                "logp": logp,
                "reward": tr.reward,
                "terminated": tr.terminated,
                "truncated": tr.truncated,
                "bootstrap_terminal": tr.terminated | (tr.f1 >= task.n_frames - 1),
                "transition": tr,
                "pos_error": task.errors(tr.x1, tr.f1)["pos"],
            }
            return (after_reset, replay, key), row

        (env, replay, key), rollout = jax.lax.scan(step, (env, replay, key), None, length=steps)
        return env, replay, key, rollout

    return jax.jit(collect)


def prepare_shared(cfg, task, directory: str | Path, reuse_prefix_from=None) -> dict:
    """One common noisy prefix, one frozen observation normalizer and paired eval starts."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "shared.pkl"
    if target.exists():
        if reuse_prefix_from is not None:
            raise FileExistsError(f"Refusing to replace shared initialization {target}")
        payload = load_checkpoint(target)
        expected = {
            **payload["identity"],
            "config": Config(**payload["identity"]["config"]).common_dictionary(),
        }
        if expected != shared_identity(cfg):
            raise ValueError(
                "Existing shared data belong to different settings; choose a new directory"
            )
        return payload
    if reuse_prefix_from is not None:
        source = Path(reuse_prefix_from)
        source = source / "shared.pkl" if source.is_dir() else source
        payload = load_checkpoint(source)
        original_config = Config(**payload["identity"]["config"]).dictionary()
        new_config = cfg.dictionary()
        for recipe in (original_config, new_config):
            recipe.pop("actor_lr_final", None)
        if json.dumps(original_config, sort_keys=True) != json.dumps(new_config, sort_keys=True):
            raise ValueError("Reusing a prefix permits only an actor_lr_final recipe change")
        if file_sha(cfg.reference) != payload["identity"]["reference_sha256"]:
            raise ValueError("The reference changed since prefix collection")
        for name, recorded in (
            ("initial_actor", "actor_initial_hash"),
            ("prefix", "prefix_hash"),
            ("evaluation_state", "eval_initial_hash"),
        ):
            tree = payload[name].params if name == "initial_actor" else payload[name]
            if tree_sha(tree) != payload[recorded]:
                raise ValueError(f"Original shared initialization has a changed {name}")
        payload["reused_initialization"] = {
            "source": str(source),
            "source_sha256": file_sha(source),
            "original_identity": payload["identity"],
            "scope": (
                "Exact prefix, normalizer, initial actor/Adam state, "
                "collector state/key and paired starts"
            ),
            "timing": "Charge the original measured preparation cost equally to every new method",
        }
        payload["identity"] = shared_identity(cfg)
        save_checkpoint(target, payload)
        write_json(
            directory / "shared.json",
            {
                key: payload[key]
                for key in (
                    "identity",
                    "actor_initial_hash",
                    "eval_initial_hash",
                    "prefix_hash",
                    "warmup_transitions",
                    "compilation_seconds",
                    "collection_seconds",
                    "preparation_seconds",
                    "reused_initialization",
                )
                if key in payload
            },
        )
        return payload
    preparation_started = time.perf_counter()
    actor = initialize_policy(cfg, jax.random.PRNGKey(cfg.seed))
    initial_key, collection_key, eval_key = jax.random.split(jax.random.PRNGKey(cfg.seed + 1000), 3)
    env = task.initial(initial_key, cfg.num_envs, random_phase=True, perturb=True)
    replay = create_replay(cfg.replay_steps, cfg.num_envs)
    steps = cfg.warmup_steps + cfg.wm_only_steps
    collect = make_collector(cfg, task, steps)
    norm = norm_init(77, min_std=0.01)
    before = time.perf_counter()
    # Explicit compilation is measured separately; no discarded environment rollout.
    executable = collect.lower(env, replay, actor.params, norm, collection_key).compile()
    compilation_seconds = time.perf_counter() - before
    before = time.perf_counter()
    env, replay, collection_key, rollout = executable(
        env, replay, actor.params, norm, collection_key
    )
    jax.block_until_ready(env.x)
    collection_seconds = time.perf_counter() - before
    obs_norm = norm_update(norm, rollout["obs"])
    eval_state = task.initial(
        jax.random.PRNGKey(cfg.eval_seed), cfg.eval_envs + 1, random_phase=False, perturb=True
    )
    nominal = task.initial(eval_key, 1, random_phase=False, perturb=False)
    eval_state = jax.tree.map(lambda batch, first: batch.at[0].set(first[0]), eval_state, nominal)
    jax.block_until_ready(eval_state.x)
    payload = {
        "identity": shared_identity(cfg),
        "initial_actor": actor,
        "actor_initial_hash": tree_sha(actor.params),
        "norm": obs_norm,
        "prefix": rollout["transition"],
        "env": env,
        "collection_key": collection_key,
        "evaluation_state": eval_state,
        "eval_initial_hash": tree_sha(eval_state),
        "prefix_hash": tree_sha(rollout["transition"]),
        "warmup_transitions": steps * cfg.num_envs,
        "compilation_seconds": compilation_seconds,
        "collection_seconds": collection_seconds,
        "preparation_seconds": time.perf_counter() - preparation_started,
    }
    save_checkpoint(target, payload)
    write_json(
        directory / "shared.json",
        {
            key: value
            for key, value in payload.items()
            if key
            in (
                "identity",
                "actor_initial_hash",
                "eval_initial_hash",
                "prefix_hash",
                "warmup_transitions",
                "compilation_seconds",
                "collection_seconds",
                "preparation_seconds",
            )
        },
    )
    return payload


def shared_identity(cfg) -> dict:
    return {
        "seed": cfg.seed,
        "num_envs": cfg.num_envs,
        "warmup_steps": cfg.warmup_steps,
        "wm_only_steps": cfg.wm_only_steps,
        "reference_sha256": file_sha(cfg.reference),
        "config": cfg.common_dictionary(),
    }


def replay_prefix(cfg, prefix) -> object:
    """Reconstruct the exact same common prefix for each method."""
    replay = create_replay(cfg.replay_steps, cfg.num_envs)
    replay, _ = jax.lax.scan(lambda carry, tr: (add_transition(carry, tr), None), replay, prefix)
    return replay


def main():
    """Prepare one common initialization dataset before starting any learner."""
    import argparse

    from racing.config import load_config
    from racing.dynamics import CrazyfliePhysics
    from racing.reference import load_reference
    from racing.task import RacingTask

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="racing/configs/common.toml")
    parser.add_argument("--shared", default="outputs/racing/reproduce/shared")
    parser.add_argument(
        "--reuse-prefix-from",
        help="Reuse an exact local prefix; permits only actor_lr_final to differ",
    )
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if not Path("/.dockerenv").is_file():
        raise RuntimeError("Use racing/run.sh")
    if not args.cpu_smoke and not any(device.platform == "gpu" for device in jax.devices()):
        raise RuntimeError("Common comparison data are prepared on GPU; --cpu-smoke is explicit")
    cfg = load_config(args.config)
    physics = CrazyfliePhysics(cfg.drone, cfg.dt, cfg.substeps)
    payload = prepare_shared(
        cfg,
        RacingTask(cfg, load_reference(cfg.reference), physics),
        args.shared,
        reuse_prefix_from=args.reuse_prefix_from,
    )
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "warmup_transitions",
                    "prefix_hash",
                    "actor_initial_hash",
                    "eval_initial_hash",
                    "preparation_seconds",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
