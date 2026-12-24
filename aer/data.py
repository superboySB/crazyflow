"""Generate demonstration states once. Render RGB on demand during training."""

import argparse
import time
from pathlib import Path

import numpy as np

from aer.physics import Flight
from aer.task import STEPS, Cases, arrived, attitude, contact, obstruction, sample, teacher


def exit_cases(count: int, split: str, index: int) -> Cases:
    """Start just past the cabinet with outward momentum, often on the wrong side."""
    if split not in ("train", "validation"):
        raise ValueError("Correction data is for training and validation only")
    room, state, goal, prompt = sample(count, split, 4000 + index, layout="screen")
    rng = np.random.default_rng([634103, index, int(split == "train")])
    # Each pair faces the same visual scene. The two instructions require either
    # returning across the room or approaching the door on this side.
    r = rng.uniform(size=(count // 2, 8)).repeat(2, axis=0)
    sign = np.where(r[:, 0] < 0.5, -1, 1)
    state[:, 0] = room[:, 8] + room[:, 10] + 0.18 + 0.42 * r[:, 1]
    state[:, 1] = sign * (room[:, 11] + 0.24 + 0.78 * r[:, 2])
    state[:, 2] = 1.63 + 0.78 * r[:, 3]
    state[:, 3] = 0.55 + 0.92 * r[:, 4]
    state[:, 4] = sign * (1.38 * r[:, 5] - 0.35)
    state[:, 5] = -0.64 * r[:, 6]
    state[:, 8] = sign * (0.73 * r[:, 7] - 0.36)
    return room, state, goal, prompt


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
    high: bool = False,
    loft: bool = False,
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
        truth = teacher(scene, state, goal, peek=peek, survey=survey, high=high, loft=loft)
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
    p.add_argument(
        "--layout", choices=("center", "mixed", "wide", "screen", "slalom", "parallel", "routes")
    )
    p.add_argument(
        "--high",
        action="store_true",
        help="Higher observation altitude and faster cruise for distant rooms",
    )
    p.add_argument("--loft", action="store_true", help="Raise the survey altitude to 2.43 m")
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--exit-recovery", action="store_true", help="Paired post-cabinet approaches")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.glob("train-*.npz")) or any(a.out.glob("forks-*.npz")):
        raise FileExistsError("Choose an empty data directory for each experiment")
    flight = Flight(sample(a.batch, "validation")[1])
    try:
        for j in range(-1, a.batches):
            start = time.monotonic()
            split = "validation" if j < 0 else "train"
            if a.exit_recovery:
                scenes = exit_cases(a.batch, split, max(j, 0))
            else:
                scenes = sample(
                    a.batch, split, max(j, 0), layout=a.layout or ("mixed" if a.mixed else "center")
                )
            d = rollout(
                flight,
                *scenes,
                123456 + j,
                noise=j >= 0,
                peek=a.peek,
                mixed=a.mixed or a.layout in ("mixed", "wide", "slalom", "parallel", "routes"),
                high=a.high or a.exit_recovery,
                loft=a.loft,
                survey=a.survey,
            )
            name = "validation" if j < 0 else f"train-{j:03d}"
            np.savez(a.out / (name + ".npz"), **d)
            print(name, round(time.monotonic() - start, 2), flush=True)
    finally:
        flight.close()
