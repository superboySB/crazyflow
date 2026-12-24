"""Paired counterfactual actions in Crazyflow for action-conditioned JEPA training."""

import argparse
from pathlib import Path

import numpy as np

from aer.physics import Flight
from aer.task import attitude, contact

HORIZON = 4


def forks(path: Path, rng: np.random.Generator, flight: Flight, n: int) -> dict[str, np.ndarray]:
    """Perturb a demonstrated command in two directions at the same initial state."""
    with np.load(path) as data:
        seq = data["trajectory"]
        idx = rng.integers(len(seq), size=n)
        scene = data["scene"][idx]
        tick = rng.integers(0, 132, size=n)
        row = seq[idx, tick]
    pair = rng.uniform(-1.0, 1.0, (n, 4)).astype(np.float32) * np.array(
        [0.72, 0.72, 0.36, 0.54], np.float32
    )
    inputs = np.clip(row[:, None, 16:20] + np.stack((pair, -pair), 1), -1.0, 1.0)
    flight.reset(np.repeat(row[:, :12], 2, axis=0))
    cmd = attitude(inputs.reshape(-1, 4))
    hit = np.zeros(n * 2, bool)
    rooms = np.repeat(scene, 2, axis=0)
    for _ in range(HORIZON):
        state = flight.step(cmd)
        hit |= contact(rooms, flight.trace).any(0)
    keep = ~hit.reshape(n, 2).any(1)
    return {
        "scene": scene[keep],
        "state": row[keep, :12],
        "previous": row[keep, 12:16],
        "action": inputs[keep],
        "future": state.reshape(n, 2, 12)[keep],
    }


def generate(root: Path, n: int) -> None:
    """Collect separate, matched intervention sets for training and validation."""
    flight = Flight(np.zeros((2 * n, 12), np.float32))
    try:
        for label, paths, repeats in [
            ("validation", [root / "validation.npz"], 1),
            ("train", sorted(root.glob("train-*.npz")), 4),
        ]:
            rng = np.random.default_rng(18461 if label == "train" else 20100)
            chunks = [forks(p, rng, flight, n) for p in paths for _ in range(repeats)]
            full = {k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
            print(label, len(full["scene"]), flush=True)
            np.savez(root / f"forks-{label}.npz", **full)
    finally:
        flight.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/nav/runs/peek"))
    parser.add_argument("--count", type=int, default=2048)
    args = parser.parse_args()
    generate(args.data, args.count)
