"""Run a standalone narrow-camera simulation actor without a teacher or prediction head."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.run import scene
from zuanfeng import physics, policy, vision

from .study import ROI


def act(
    actor: dict, rgb: jax.Array, roll_pitch: jax.Array, previous: jax.Array, memory: jax.Array
) -> tuple:
    """Apply the optical support and emit one command with the updated GRU state."""
    image = jnp.where(jnp.asarray(ROI)[None, ..., None], rgb, 0.0)
    return policy.visual_step(actor, vision.features(image), roll_pitch, previous, memory)


def main() -> None:
    """Print a two-frame example with a fixed scene and no privileged control input."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", type=Path)
    args = p.parse_args()
    actor = policy.load_policy(args.policy)
    world = scene(jax.random.key(918231), 1, False)
    state = world.initial
    previous = physics.NEUTRAL[None]
    memory = policy.empty_history(actor, 1)
    for i in range(2):
        rgb = vision.render(
            state[:, :3], physics.rotation(state), world.roll, world.half, world.sensor_keys[i]
        )
        command, memory = act(actor, rgb, physics.angles(state), previous, memory)
        print("frame", i, "control", np.asarray(command[0]), "memory shape", memory.shape)
        state, _ = physics.step(state, previous, command, world.disturbances[i])
        previous = command


if __name__ == "__main__":
    main()
