"""Predeclared flat-wall, branching and swept openings. No policy or teacher is loaded."""

import argparse
from pathlib import Path

import numpy as np

from flight.sealed import verify

SEED = 815139
SIMULATION = 5403
N = 2048
NAMES = ("opposed notches", "forked rails", "diagonal hooks", "staggered steps")
# Each line is the tangent coordinate along an edge and an outward distance.
# Every edge has seven extra vertices. The training set uses two 10-point
# protrusions instead. All four profiles here have different turning angles.
PROFILES = np.array(
    [
        [
            [0.15, 0],
            [0.18, 0.77],
            [0.31, 0.83],
            [0.52, 0.20],
            [0.68, 0.96],
            [0.79, 0.84],
            [0.82, 0],
        ],
        [[0.21, 0], [0.14, 0.89], [0.22, 1.0], [0.43, 0.54], [0.77, 1.07], [0.85, 0.98], [0.68, 0]],
        [
            [0.27, 0],
            [0.14, 0.63],
            [0.60, 1.01],
            [0.85, 0.79],
            [0.39, 0.52],
            [0.46, 0.28],
            [0.57, 0],
        ],
        [
            [0.17, 0],
            [0.17, 0.95],
            [0.37, 0.95],
            [0.37, 0.38],
            [0.80, 0.38],
            [0.80, 0.12],
            [0.71, 0],
        ],
    ]
)


def plans(n: int = N, seed: int = SEED) -> dict[str, np.ndarray]:
    """Make balanced families, each with an independently generated vehicle start."""
    if n < 4 or n % 4:
        raise ValueError("Need four equal aperture groups")
    rng = np.random.default_rng(seed)
    u = rng.uniform
    pos = u([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = u([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = u(-0.085, 0.085, (n, 2))
    roll = np.deg2rad(u(-55.0, 55.0, n))
    c, s = np.cos(roll), np.sin(roll)
    basis = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], axis=1)
    half = u([0.132, 0.058], [0.182, 0.092], (n, 2))
    group = np.arange(n) % 4
    rng.shuffle(group)
    anchor = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    v = np.empty((n, 32, 2))
    for k in range(4):
        shape = PROFILES[group if k in (0, 2) else (group + 1) % 4]
        t, r = shape[..., 0], shape[..., 1]
        mirror = rng.random((n, 1)) < 0.5
        t = np.where(mirror, 1.0 - t[:, ::-1], t)
        r = np.where(mirror, r[:, ::-1], r)
        t = (t - 0.5) * u(0.54, 0.99, (n, 1)) + u(0.40, 0.60, (n, 1))
        # No arm can reach around a corner into its neighbour's strip.
        r = r * u(0.56, 2.01, (n, 1)) * (0.32 if k % 2 else 1.0)
        a = anchor[k]
        b = anchor[(k + 1) % 4]
        v[:, 8 * k] = a
        v[:, 8 * k + 1 : 8 * k + 8] = a + t[..., None] * (b - a) + r[..., None] * 0.5 * (a + b)
    verify(v, half)
    world = center[:, None, :] + (v * half[:, None, :]) @ basis
    return dict(
        pos=pos.astype("f"),
        vel=vel.astype("f"),
        vertices=world.astype("f"),
        nverts=np.full(n, 32, np.int32),
        sample_id=np.arange(n),
        family=group + 23,
        safe_roll=roll.astype("f"),
        safe_center=center.astype("f"),
        half=half.astype("f"),
        shape_seed=np.int32(seed),
        dt=np.float32(0.04),
        quat_xyzw=np.broadcast_to(np.array([0, 0, 0, 1], np.float32), (n, 1, 4)),
        thrust=np.zeros((n, 1), np.float32),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/pulse/test.npz"))
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.out, **plans())
