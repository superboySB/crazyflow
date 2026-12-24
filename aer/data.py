"""Generate demonstration states once. Render RGB on demand during training."""

import argparse
import time
from pathlib import Path

import numpy as np

from aer.physics import Flight
from aer.task import STEPS, arrived, attitude, contact, obstruction, sample, teacher


def rollout(
    flight: Flight,
    scene: np.ndarray,
    initial: np.ndarray,
    goal: np.ndarray,
    instruction: np.ndarray,
    seed: int,
    noise: bool = True,
    peek: bool = False,
    mixed: bool = False,
    survey: bool = False,
) -> dict[str, np.ndarray]:
    """Keep collision-free approaches with a stable final hover."""
    rng = np.random.default_rng(seed)
    state = flight.reset(initial)
    n = len(scene)
    if peek and noise and not mixed:
        scene[scene[:, 12] > 0, 12] = rng.uniform(1.49, 1.92, size=int((scene[:, 12] > 0).sum()))
    perturb = np.zeros((n, 4), np.float32)
    scale = rng.uniform(0.01, 0.19, (n, 1)).astype(np.float32) if noise else 0.0
    previous = np.zeros((n, 4), np.float32)
    hit = np.zeros(n, bool)
    records = []
    blocked = obstruction(scene, initial, goal)
    stable = np.zeros(n, int)
    for _ in range(STEPS):
        truth = teacher(scene, state, goal, peek=peek, survey=survey)
        perturb = 0.88 * perturb + 0.475 * rng.standard_normal((n, 4), dtype=np.float32) * scale
        done = arrived(state, goal)
        stable = np.where(done, stable + 1, 0)
        action = np.clip(truth + perturb * [1.0, 1.0, 0.4, 0.65], -1.0, 1.0).astype(np.float32)
        records.append(np.concatenate([state, previous, truth, done[:, None]], axis=-1))
        state = flight.step(attitude(action))
        hit |= contact(scene, flight.trace).any(0)
        previous = action
    keep = (stable >= 5) & ~hit
    report = {
        "n": n,
        "blocked": int(blocked.sum()),
        "ok": int(keep.sum()),
        "collision": int(hit.sum()),
        "missed": int(((stable < 5) & ~hit).sum()),
        "mean_error": round(float(np.linalg.norm(state[:, :3] - goal, axis=1).mean()), 4),
    }
    print(report, flush=True)
    return dict(
        scene=scene[keep], instruction=instruction[keep], trajectory=np.stack(records, axis=1)[keep]
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("/nav/runs/data"))
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--peek", action="store_true")
    p.add_argument(
        "--survey",
        action="store_true",
        help="Ascend before choosing a side, with a higher sightline than --peek",
    )
    p.add_argument("--mixed", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.glob("train-*.npz")) or any(a.out.glob("forks-*.npz")):
        raise FileExistsError("Choose an empty data directory for each experiment")
    flight = Flight(sample(a.batch, "validation")[1])
    try:
        for j in range(-1, a.batches):
            start = time.monotonic()
            split = "validation" if j < 0 else "train"
            scenes = sample(a.batch, split, max(j, 0), layout="mixed" if a.mixed else "center")
            d = rollout(
                flight,
                *scenes,
                123456 + j,
                noise=j >= 0,
                peek=a.peek,
                mixed=a.mixed,
                survey=a.survey,
            )
            name = "validation" if j < 0 else f"train-{j:03d}"
            np.savez(a.out / (name + ".npz"), **d)
            print(name, round(time.monotonic() - start, 2), flush=True)
    finally:
        flight.close()
