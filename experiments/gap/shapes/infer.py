"""Run a complete polygon flight with a single policy and no teacher inputs."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.run import scene
from zuanfeng import physics, policy, task, vision

from . import geometry as geo


def main() -> None:
    """Render the chosen gate for the simulator. Only pixels and IMU reach the policy."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--policy", type=Path, default=Path(__file__).parent / "weights/seed581-bptt.npz"
    )
    p.add_argument("--shape", choices=geo.SHAPES, default="octagon")
    p.add_argument("--key", type=int, default=987920)
    p.add_argument("--index", type=int, choices=range(128), default=0, metavar="0..127")
    args = p.parse_args()
    actor = policy.load_policy(args.policy)
    shape = geo.SHAPES.index(args.shape)
    s = scene(jax.random.key(args.key), 128, False)

    def step(state: tuple, i: jax.Array) -> tuple:
        x, last, h = state
        rgb = geo.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i], shape)
        cmd, h = policy.visual_step(actor, vision.features(rgb), physics.angles(x), last, h)
        y, ticks = physics.step(x, last, cmd, s.disturbances[i])
        return (y, cmd, h), (ticks, cmd)

    state = (
        s.initial,
        jnp.broadcast_to(physics.NEUTRAL, (128, 4)),
        policy.empty_history(actor, 128),
    )
    ticks, commands = jax.lax.scan(step, state, jnp.arange(task.N))[1]
    score = geo.assess(ticks, s, shape)
    idx = args.index
    for t, u in enumerate(np.asarray(commands[:, idx])):
        print(f"{t * 0.04:.2f}", *u)
    print(
        args.shape,
        "success",
        bool(score["success"][idx]),
        "margin_mm",
        float(score["margin"][idx]) * 1000,
    )


if __name__ == "__main__":
    main()
