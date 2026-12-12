"""Collect deterministic teacher trajectories in the unmodified Crazyflow ToF simulator."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow.tof.config import env_config, load_config
from crazyflow.tof.env import ToFEnv
from crazyflow.tof.policy import load_policy

TEACHERS = {
    "ppo": ("crazyflow", "aa22c24446581c9c65ce025b0337b5faa0e01d29345bfd289b3bcb12d941a5bc"),
    "appo": ("appo", "74247e85a2f56f2ba524e0c6ff32a739b64eae67aca3c3904d1214e933af4895"),
}


def teacher_params(name):
    folder, digest = TEACHERS[name]
    path = Path("assets/trained_policies") / folder / "policy.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected teacher weights in {path}")
    return load_policy(path)[1]


def config(map_seed):
    return replace(env_config(load_config()["environment"]), map_seed=map_seed)


def encode(layers, x):
    for layer in layers:
        x = jax.nn.elu(x @ layer["kernel"] + layer["bias"])
    return x


def forward(p, obs):
    x = (obs - p["obs_mean"]) / (jnp.sqrt(p["obs_var"]) + 0.01)
    z = encode(p["actor"][:-1], x)
    last = p["actor"][-1]
    return x, z, z @ last["kernel"] + last["bias"]


def collect(env, length):
    @jax.jit
    def sample(p, initial):
        def step(state, _):
            x, z, action = forward(p, state.obs)
            nxt, result = env.step(state, action)
            # For a held-out linear probe only. Never read these labels in student training.
            labels = jnp.concatenate(
                [
                    result.terminal_vel,
                    result.terminal_obstacle_distance[:, None],
                    result.terminal_distance[:, None],
                ],
                axis=1,
            )
            return nxt, dict(x=x, z=z, u=jnp.tanh(action), done=result.done, labels=labels)

        return jax.lax.scan(step, initial, None, length=length)[1]

    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=256)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    print(jax.devices())
    for split, map_seed, seed, worlds in [
        ("train", 5711, 71, args.worlds),
        ("probe", 5712, 72, args.worlds // 4),
    ]:
        env = ToFEnv(config(map_seed), worlds, jax.devices()[0].platform)
        initial = env.reset(jax.random.key(seed))
        sample = collect(env, args.steps)
        for name in TEACHERS:
            batch = jax.device_get(sample(teacher_params(name), initial))
            if not all(np.isfinite(a).all() for a in batch.values()):
                raise ValueError("invalid transitions")
            np.savez(args.output / f"{name}-{split}.npz", **batch)
            print(name, split, batch["x"].shape, "episode boundaries", batch["done"].sum())
    (args.output / "collection.json").write_text(json.dumps(vars(args), default=str, indent=2))


if __name__ == "__main__":
    main()
