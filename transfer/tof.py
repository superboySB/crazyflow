"""Sample two deterministic ToF teachers and score first episodes under matched noise."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from crazyflow.tof.config import env_config, load_config
from crazyflow.tof.env import EnvState, ToFEnv
from crazyflow.tof.policy import act, load_policy


def teacher(name: str) -> dict:
    """Read actor parameters and frozen observation statistics."""
    path = Path("assets/trained_policies") / ("crazyflow" if name == "ppo" else "appo")
    return load_policy(path / "policy.npz")[1]


def new_env(map_seed: int, worlds: int) -> ToFEnv:
    """Create an independent scene pool with the published environment settings."""
    cfg = replace(env_config(load_config()["environment"]), map_seed=map_seed)
    return ToFEnv(cfg, worlds, jax.devices()[0].platform)


def normalize(p: dict, x: jax.Array) -> jax.Array:
    """Apply the observation scaling used by the teacher."""
    return (x - p["obs_mean"]) / (jnp.sqrt(p["obs_var"]) + 0.01)


def make_sampler(env: ToFEnv) -> Callable:
    """Compile a fixed-length teacher rollout for this scene pool."""

    @jax.jit
    def sample(p: dict, start: EnvState) -> dict[str, jax.Array]:
        def step(s: EnvState, _: None) -> tuple[EnvState, dict[str, jax.Array]]:
            raw = act(p, s.obs)
            nxt, r = env.step(s, raw)
            # Physical labels are diagnostics only. They are never sent to the optimizer.
            labels = jnp.column_stack(
                (r.terminal_vel, r.terminal_obstacle_distance, r.terminal_distance)
            )
            return nxt, {
                "x": normalize(p, s.obs),
                "u": jnp.tanh(raw),
                "done": r.done,
                "labels": labels,
            }

        return jax.lax.scan(step, start, None, length=256)[1]

    return sample


def collect() -> None:
    """Record paired sensor and command sequences on disjoint map pools."""
    for split, map_seed, seed, worlds in [("train", 5711, 71, 1024), ("probe", 5712, 72, 256)]:
        env = new_env(map_seed, worlds)
        initial = env.reset(jax.random.key(seed))

        sample = make_sampler(env)
        for name in ["ppo", "appo"]:
            data = jax.device_get(sample(teacher(name), initial))
            assert all(np.isfinite(x).all() for x in data.values())
            np.savez(f"/data/{name}-{split}.npz", **data)
            print(split, name, data["x"].shape, "ends", data["done"].sum())


if __name__ == "__main__":
    print(jax.__version__, jax.devices())
    collect()
