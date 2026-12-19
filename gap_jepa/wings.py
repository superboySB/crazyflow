"""Train with randomized trapezoidal side extensions around a hidden safe strip."""

import argparse
from pathlib import Path

import numpy as np

from .tight import random_shapes


def wings(n: int, seed: int) -> dict[str, np.ndarray]:
    """Construct 12-vertex openings with four independently sloped outer wings."""
    rng = np.random.default_rng(seed)
    base = random_shapes(n, seed + 1773)
    length = rng.uniform([0.122, 0.052], [0.208, 0.112], (n, 2))
    angle = np.deg2rad(rng.uniform(-65.0, 65.0, n))
    c, s = np.cos(angle), np.sin(angle)
    axes = np.stack((np.stack([c, s], -1), np.stack([-s, c], -1)), 1)
    # Each of the four winglets can have different depth and a trapezoidal slope.
    radius = rng.uniform(0.40, 1.94, (n, 4))
    present = rng.random((n, 4)) < rng.uniform(0.19, 1.0, (n, 1))
    depth = radius * np.where(present, 1.0, 0.03)
    inner = rng.uniform(0.26, 0.76, (n, 4))
    outer = inner + rng.uniform(-0.16, 0.19, (n, 4))
    outer = np.where(present, outer, inner + 0.07)
    gain = rng.uniform(0.72, 1.23, (n, 4))
    p = np.empty((n, 12, 2))
    for i, (x, y) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        triple = np.stack(
            [
                np.stack((np.ones(n), 1 + depth[:, i] * gain[:, i]), 1),
                np.stack((outer[:, i], 1 + depth[:, i]), 1),
                np.stack((inner[:, i], np.ones(n)), 1),
            ],
            1,
        )
        p[:, 3 * i : 3 * i + 3] = (triple if i % 2 == 0 else triple[:, ::-1]) * [x, y]
    # Always render a mix. Quarter of starts retain less extreme rounded forms.
    chosen = rng.random(n) > 0.24
    core = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    base["vertices"][chosen] = ((p * length[:, None, :]) @ axes)[chosen]
    coords = (core * length[:, None, :]) @ axes
    base["core_vertices"][chosen, :4] = coords[chosen]
    base["core_vertices"][chosen, 4:] = coords[chosen, :1]
    base["core_nverts"][chosen] = 4
    return base


def main() -> None:
    """Create fresh flight starts and validation, without touching a test archive."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("outputs/osjg/wings"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for tag, n, seed in (("flights", 16384, 98531), ("pilot", 1024, 98532)):
        rng = np.random.default_rng(seed + 100)
        pos = rng.uniform([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
        vel = rng.uniform([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
        data = wings(n, seed)
        pos[:, 0, 1:3] -= data["offset"]
        np.savez(
            args.out / (tag + ".npz"),
            **data,
            pos=pos.astype(np.float32),
            vel=vel.astype(np.float32),
            sample_id=np.arange(n),
        )


if __name__ == "__main__":
    main()
