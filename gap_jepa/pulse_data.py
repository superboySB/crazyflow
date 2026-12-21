"""Parametric overhang training mixture and independently sampled starts."""

import argparse
from pathlib import Path

import numpy as np

TRAIN_SEED = 293171
PILOT_SEED = 911387


def plans(n: int, seed: int, *, narrow: bool = False) -> dict[str, np.ndarray]:
    """Generate random engagement states and two reentrant wall profiles."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    pos = u([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = u([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = u(-0.09, 0.09, (n, 2))
    # Use opening-centred coordinates in the simulator for this curriculum.
    pos[:, 0, 1:] -= center
    roll = np.deg2rad(u(-60, 60, n))
    c, s = np.cos(roll), np.sin(roll)
    basis = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], axis=1)
    half = u([0.126, 0.057], [0.193, 0.103], (n, 2))
    if narrow:
        half[:, 1] = 0.045 + (half[:, 1] - 0.057) * 0.63
    core = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half[:, None, :] @ basis
    sides = np.zeros((n, 2), int)
    sides[:, 0] = rng.choice(4, n, p=[0.45, 0.04, 0.47, 0.04])
    sides[:, 1] = (sides[:, 0] + rng.choice([1, 2, 3], n, p=[0.09, 0.82, 0.09])) % 4
    if narrow:
        omit = rng.choice(4, n, p=[0.12, 0.39, 0.10, 0.39])
        sides = np.broadcast_to(np.arange(4), (n, 4))[
            np.arange(4)[None, :] != omit[:, None]
        ].reshape(n, 3)
    sides.sort(1)
    k = sides.shape[1]
    spacing = u(0.045, 0.185, (n, k, 1))
    x = u(0.23, 0.77, (n, k, 1))
    w = u(0.19, 0.51, (n, k, 2))
    left = np.maximum(x - w[:, :, 0:1], 0.018)
    right = np.minimum(x + w[:, :, 1:], 0.982)
    neck = x - spacing
    arm = x + spacing
    gap = u(0.06, 0.67, (n, k, 1))
    roof = u(0.61, 2.47, (n, k, 1)) * np.where(sides[..., None] % 2 == 0, 1.0, 0.53)
    b = np.concatenate(
        [
            neck,
            neck,
            left,
            left,
            left + 0.12 * (right - left),
            right - 0.12 * (right - left),
            right,
            right,
            arm,
            arm,
        ],
        -1,
    )
    cap = u(0.74, 1.24, (n, k, 2))
    h = np.concatenate(
        [
            np.zeros_like(gap),
            gap,
            gap,
            gap + 0.24,
            cap + 0.28,
            gap + 0.24,
            gap,
            gap,
            np.zeros_like(gap),
        ],
        -1,
    )
    h *= roof
    # Cases close to a simple convex gap retain the same angular support.
    easy = rng.random(n) < 0.16
    h[easy] *= 0.17
    start = core[np.arange(n)[:, None], sides]
    line = core[np.arange(n)[:, None], (sides + 1) % 4] - start
    extra = (
        start[:, :, None]
        + b[..., None] * line[:, :, None]
        + h[..., None] * (start + 0.5 * line)[:, :, None]
    )
    v = np.empty((n, 4 + 10 * k, 2))
    for i in range(4):
        shift = i + 10 * (sides < i).sum(-1)
        v[np.arange(n), shift] = core[:, i]
    for i in range(k):
        shift = sides[:, i] + 1 + 10 * i
        v[np.arange(n)[:, None], shift[:, None] + np.arange(10)] = extra[:, i]
    return dict(
        pos=pos.astype("f"),
        vel=vel.astype("f"),
        vertices=v.astype("f"),
        nverts=np.full(n, 4 + 10 * k, np.int32),
        core_vertices=core.astype("f"),
        core_nverts=np.full(n, 4, np.int32),
        sample_id=np.arange(n),
        safe_roll=roll.astype("f"),
        half=half.astype("f"),
        seed=np.int32(seed),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/pulse"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, n, seed in (("train", 32768, TRAIN_SEED), ("pilot", 2048, PILOT_SEED)):
        data = plans(n, seed)
        np.savez(args.out / f"{name}.npz", **data)
