"""Native paired first-episode evaluation. Each task and budget use fixed, disjoint trials."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from policy import Params, action, deploy, load


def students(directory: Path, bundled: bool) -> dict[str, Params]:
    """Verify each student against its recorded digest before loading."""
    root = Path("/code/evidence") if bundled else Path("/results")
    group = root / directory.parent.name / directory.name
    paths = sorted(group.glob("[0-9]*-*.npz"))
    if not paths:
        raise ValueError(f"No trained policies in {group}")
    for path in paths:
        info = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Changed policy {path}")
    return {path.stem: load(path) for path in paths}


def save(directory: Path, data: dict, bundled: bool) -> None:
    """Keep replays separate from the original episode records."""
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / ("recheck.npz" if bundled else "episodes.npz")
    np.savez_compressed(path, **data)
    print(path, len(data["map_ids"]), "episodes per policy")


def evaluate_tof(stage: str, names: list[str], bundled: bool, resume: bool) -> None:
    """Evaluate the native obstacle courses with matched noise and first resets."""
    from crazyflow.tof.env import EnvState
    from tof import act, new_env, normalize, teacher

    Carry = tuple[jax.Array, EnvState, jax.Array, jax.Array, jax.Array]
    map_seed, seed, worlds = {
        "short": (6751, 127, 512),
        "long": (6752, 128, 1024),
        "confirm": (6753, 129, 1024),
        "warm": (6754, 130, 1024),
        "readout": (6755, 131, 1024),
        "replica": (6756, 132, 1024),
        "refit": (6757, 133, 1024),
    }[stage]
    env = new_env(map_seed, worlds)
    initial = env.reset(jax.random.key(seed))

    @jax.jit
    def fly(p: dict, scaler: dict, start: EnvState) -> tuple[jax.Array, jax.Array]:
        def step(carry: Carry) -> Carry:
            i, s, live, reward, outcome = carry
            s = s.replace(key=jax.random.fold_in(start.key, i))
            if "actor" in p:
                raw = act(p, s.obs)
            else:
                raw = deploy(p, normalize(scaler, s.obs))[0]
            bad = ~jnp.isfinite(raw).all(-1)
            nxt, result = env.step(s, jnp.where(bad[:, None], 0.0, raw))
            bad |= ~jnp.isfinite(result.terminal_pos).all(-1) | ~jnp.isfinite(result.reward)
            stop = live & (result.done | bad)
            code = jnp.select(
                [bad, result.collision, result.instability, result.success], [4, 2, 3, 1], 0
            )
            reward += jnp.where(live & jnp.isfinite(result.reward), result.reward, 0.0)
            return i + 1, nxt, live & ~stop, reward, jnp.where(stop, code, outcome)

        def running(carry: Carry) -> jax.Array:
            return (carry[0] < env.config.max_episode_steps) & carry[2].any()

        start_state = (
            0,
            start,
            jnp.ones(worlds, bool),
            jnp.zeros(worlds),
            jnp.zeros(worlds, jnp.int32),
        )
        return jax.lax.while_loop(running, step, start_state)[3:]

    for name in names:
        directory = Path("/results") / stage / name
        expert = teacher(name)
        scaler = {k: expert[k] for k in ("obs_mean", "obs_var")}
        data = {"map_ids": np.asarray(initial.map_id), "seed": seed, "map_seed": map_seed}
        directory.mkdir(exist_ok=True, parents=True)
        progress = directory / ("recheck.partial.npz" if bundled else "episodes.partial.npz")
        if resume:
            with np.load(progress) as prev:
                for k, value in data.items():
                    np.testing.assert_array_equal(value, prev[k])
                data.update(prev)
        for key, p in {"teacher": expert, **students(directory, bundled)}.items():
            if key != "teacher" and key in data:
                continue
            rewards, outcomes = jax.device_get(fly(p, scaler, initial))
            if key == "teacher" and key in data:
                np.testing.assert_array_equal(data[key], outcomes)
            data[key] = outcomes
            data[key + "_return"] = rewards
            tmp = progress.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **data)
            tmp.replace(progress)
            print(name, key, np.bincount(outcomes, minlength=5), rewards.mean())
        save(directory, data, bundled)
        progress.unlink()


def evaluate_balloon(stage: str, bundled: bool) -> None:
    """Run noisy contact trials with the original environment and event scorer."""
    from balloon import load_checkpoint, make_flight, score

    seeds = {"short": [8530], "long": [8531, 8532]}[stage]
    directory = Path("/results") / stage / "balloon"
    expert, cfg, _ = load_checkpoint("examples/balloon/policy.npz")
    data = {"map_ids": np.arange(256 * len(seeds)), "seeds": seeds}
    mapping = {
        "timeout": 0,
        "hit": 1,
        "too_fast_contact": 2,
        "floor": 3,
        "out_of_bounds": 4,
        "tracking_lost": 5,
        "nonfinite": 6,
    }
    # Keep the native rollout and scorer. Only replace its policy callback for students.
    module = importlib.import_module("crazyflow.balloon.rollout")
    original = module.apply_policy
    try:
        fly = make_flight(cfg)
        for key, p in {"teacher": expert, **students(directory, bundled)}.items():
            module.apply_policy = original if key == "teacher" else action
            runs = []
            for seed in seeds:
                batch, flight = jax.device_get(fly(p, jax.random.key(seed)))
                runs.extend(score(batch, flight, cfg))
            data[key] = np.array([mapping[r["outcome"]] for r in runs])
            data[key + "_time"] = np.array([r["event_time_s"] for r in runs])
            print(key, np.bincount(data[key], minlength=7))
    finally:
        module.apply_policy = original
    save(directory, data, bundled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["tof", "balloon"])
    parser.add_argument(
        "stage", choices=["short", "long", "confirm", "warm", "readout", "replica", "refit"]
    )
    parser.add_argument("--tasks", choices=["ppo", "appo"], nargs="+", default=["ppo", "appo"])
    parser.add_argument(
        "--bundled", action="store_true", help="Evaluate committed weights into recheck.npz"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted ToF evaluation with unchanged weights",
    )
    args = parser.parse_args()
    if args.family == "balloon" and args.stage not in {"short", "long"}:
        parser.error("Balloon only has short and long results.")
    print(jax.devices())
    if args.family == "tof":
        evaluate_tof(args.stage, args.tasks, args.bundled, args.resume)
    else:
        evaluate_balloon(args.stage, args.bundled)
