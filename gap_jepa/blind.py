"""Independent test of unfiltered starts and re-entrant openings with deep side cavities."""

import argparse
from pathlib import Path

import numpy as np

SIZE = 12
SEED = 704936
FAMILIES = ("H", "U", "Z", "L")


def gates(n: int = 2048, seed: int = SEED) -> dict[str, np.ndarray]:
    """Generate a fresh set without any successful-plan or trajectory filtering.

    Each opening contains a central rectangle. Upper and lower edge extensions
    give horizontal bar profiles resembling the letters H, U, Z or L.
    """
    rng = np.random.default_rng(seed)
    pos = rng.uniform([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = rng.uniform([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = rng.uniform(-0.085, 0.085, (n, 2))
    roll = np.deg2rad(rng.uniform(-55, 55, n))
    c, s = np.cos(roll), np.sin(roll)
    axes = np.stack((np.stack([c, s], -1), np.stack([-s, c], -1)), 1)
    half = rng.uniform([0.132, 0.058], [0.182, 0.092], (n, 2))
    families = np.arange(n, dtype=np.int32) % len(FAMILIES)
    rng.shuffle(families)
    v = np.empty((n, SIZE, 2), np.float32)
    count = np.empty(n, np.int32)
    for i, k in enumerate(families):
        # The central free bar has height 2 in local canonical coordinates.
        # Two side columns can extend above and/or below it independently.
        top_left, top_right, bot_left, bot_right = (
            (1, 1, 1, 1),
            (1, 1, 0, 0),
            (1, 0, 0, 1),
            (1, 0, 0, 0),
        )[k]
        a, b = -rng.uniform(0.36, 0.71), rng.uniform(0.36, 0.71)
        tl, tr, bl, br = 1 + rng.uniform(0.78, 1.70, 4) * np.array(
            [top_left, top_right, bot_left, bot_right]
        )
        points = [(-1.0, -bl)]
        if bot_left:
            points.extend([(a, -bl), (a, -1.0)])
        if bot_right:
            points.extend([(b, -1.0), (b, -br)])
        points.extend([(1.0, -br), (1.0, tr)])
        if top_right:
            points.extend([(b, tr), (b, 1.0)])
        if top_left:
            points.extend([(a, 1.0), (a, tl)])
        points.append((-1.0, tl))
        q = np.asarray(points)
        if rng.integers(2):
            q = -q
        if rng.integers(2):
            q = q[::-1] * [-1, 1]
        mapped = center[i] + (q * half[i]) @ axes[i]
        count[i] = len(mapped)
        v[i, : len(mapped)] = mapped
        v[i, len(mapped) :] = mapped[0]
    return dict(
        pos=pos.astype(np.float32),
        vel=vel.astype(np.float32),
        quat_xyzw=np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1, 4)),
        thrust=np.zeros((n, 1), np.float32),
        dt=np.float32(0.04),
        sample_id=np.arange(n),
        vertices=v,
        nverts=count,
        shape_seed=np.int32(seed),
        family=families + 7,
        safe_center=center.astype(np.float32),
        safe_roll=roll.astype(np.float32),
    )


def main() -> None:
    """Write the final evaluation set with geometry and one initial state per case."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/osjg/blind.npz"))
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez(args.output, **gates())


if __name__ == "__main__":
    main()
