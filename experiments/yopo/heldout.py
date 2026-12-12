"""Evaluate unregularized YOPO costs on a fixed distribution of held-out states."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flight import checkpoints

from crazyflow.yopo import model, planner, world


@jax.jit
def evaluate(
    weights: model.State,
    image: jax.Array,
    pos: jax.Array,
    rot: jax.Array,
    obs: jax.Array,
    field: jax.Array,
) -> dict:
    """Use the original task objective, averaged over the 15 candidate trajectories."""
    pred, _ = model.apply(*weights, image[..., None], planner.prepare_input(obs))
    ids = jnp.zeros((len(image),), jnp.int32)
    total, details = planner.loss(
        pred, pos, rot, obs, lambda p: world.query_esdf(field[None], ids, p), 0.35
    )
    return dict(task=total, **details)


def main() -> None:
    """Use matching pose, state, response and depth masks for all checkpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("outputs/jepa-adapt"))
    parser.add_argument("--data", type=Path, default=Path("outputs/jepa-data"))
    args = parser.parse_args()
    with np.load(args.data / "forest-003.npz") as data:
        depth = data["depth"].astype(np.float32) / 65535.0
        pos, rot, field = data["pos"], data["rot"], jnp.asarray(data["esdf"])
    obs = np.asarray(jax.jit(planner.sample_obs)(jax.random.key(2603), jnp.asarray(rot)))
    u = np.random.default_rng(1309).random((2 * len(depth), 6, 10))[len(depth) :]
    report = {}
    for name, file in checkpoints(args.models).items():
        weights = model.load(file)
        report[name] = {}
        for drop in (0.0, 0.25, 0.5):
            missing = (u < drop).repeat(16, 1).repeat(16, 2)
            image = np.where(missing, np.float32(1), depth)
            rows = []
            for start in range(0, len(depth), 16):
                s = slice(start, start + 16)
                rows.append(evaluate(weights, image[s], pos[s], rot[s], obs[s], field))
            result = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            print(name, drop, result)
            report[name][f"{drop:g}"] = result
    (args.models / "heldout.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
