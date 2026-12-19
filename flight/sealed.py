"""A final, independently seeded set of irregular openings with a verified free strip."""

import argparse
from pathlib import Path

import numpy as np

SEED = 684122
WIDTH = 32
FAMILIES = ("ripple", "keyhole", "curved-horns", "pinwheel")
CORNERS = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])


def extension(family: int, side: int, rng: np.random.Generator) -> np.ndarray:
    """Map each outward lobe into the disjoint strip adjoining one rectangle edge."""
    a, b = CORNERS[side], CORNERS[(side + 1) % 4]
    d = b - a
    normal = np.array([d[1], -d[0]]) / 2
    if family == 11 and side % 2 == 0:
        t = np.linspace(0.045, 0.955, 13)
        ph = rng.uniform(0, 2 * np.pi)
        h = (
            rng.uniform(0.85, 1.65)
            * np.sin(np.pi * t) ** 0.45
            * (0.54 + 0.46 * np.cos(6 * np.pi * t + ph))
        )
    elif family == 12 and side % 2 == 0:
        # A bulb behind a narrower opening produces an overhang on each side.
        theta = np.linspace(-2.67, 2.67, 11)
        x = rng.uniform(0.32, 0.68) + rng.uniform(0.19, 0.285) * np.sin(theta)
        t = np.r_[x[0], x, x[-1]]
        h = rng.uniform(0.94, 1.65) * np.r_[0.0, 0.65 + 0.35 * np.cos(theta), 0.0]
    elif family == 13 and side % 2:
        theta = np.linspace(-np.pi / 2, np.pi / 2, 13)
        height = np.cos(theta)
        sweep = rng.choice([-1.0, 1.0]) * rng.uniform(0.15, 0.23) * np.sin(height * np.pi * 1.25)
        t = 0.5 + sweep + rng.uniform(0.19, 0.25) * np.sin(theta)
        h = rng.uniform(0.40, 0.74) * height
    elif family == 14:
        # Four offsets in the same winding direction, each with a rounded outer lip.
        t = np.array([0.20, 0.16, 0.29, 0.52, 0.84, 0.62, 0.58]) + rng.uniform(-0.06, 0.06)
        h = (
            np.array([0.0, 0.48, 0.86, 1.0, 0.94, 0.62, 0.0])
            * rng.uniform(0.88, 1.5)
            * (0.48 if side % 2 else 1.0)
        )
    else:
        return a[None]
    return np.vstack((a, a + t[:, None] * d + h[:, None] * normal))


def verify(v: np.ndarray, half: np.ndarray) -> None:
    """Check simple CCW boundaries and a rectangular witness for a 70 x 20 mm half-shadow."""

    def cross(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]

    edge = np.roll(v, -1, axis=1) - v
    if np.any(cross(v, edge).sum(1) <= 0) or np.any(np.linalg.norm(edge, axis=-1) < 1.0e-6):
        raise ValueError("Invalid winding or zero-length edge")
    # Each segment stays outside the open safe rectangle on at least one common axis.
    end = v + edge
    safe = (np.minimum(v, end) >= 1.0 - 1.0e-9) | (np.maximum(v, end) <= -1.0 + 1.0e-9)
    if not safe.any(-1).all() or np.any(half <= [0.07, 0.02]):
        raise ValueError("Insufficient space for the aligned vehicle")
    a, b = np.triu_indices(v.shape[1], 2)
    nonadjacent = (b - a) < v.shape[1] - 1
    a, b = a[nonadjacent], b[nonadjacent]

    def straddles(i: np.ndarray, j: np.ndarray) -> np.ndarray:
        x = cross(edge[:, i], v[:, j] - v[:, i])
        y = cross(edge[:, i], end[:, j] - v[:, i])
        return x * y <= 0

    lo, hi = np.minimum(v, end), np.maximum(v, end)
    overlaps = ((lo[:, a] <= hi[:, b]) & (lo[:, b] <= hi[:, a])).all(-1)
    if (overlaps & straddles(a, b) & straddles(b, a)).any():
        raise ValueError("Intersecting non-adjacent edges")
    if not np.all((cross(edge, np.roll(edge, -1, axis=1)) < 0).any(-1)):
        raise ValueError("Expected at least one reflex vertex")


def gates(n: int = 2048, seed: int = SEED) -> dict[str, np.ndarray]:
    """Use new unfiltered starts, poses and shapes. No other flight archive is read."""
    if n % 4 or n <= 0:
        raise ValueError("Need equally sized families")
    rng = np.random.default_rng(seed)
    pos = rng.uniform([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = rng.uniform([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = rng.uniform(-0.085, 0.085, (n, 2))
    roll = np.deg2rad(rng.uniform(-55.0, 55.0, n))
    c, s = np.cos(roll), np.sin(roll)
    axes = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), 1)
    half = rng.uniform([0.132, 0.058], [0.182, 0.092], (n, 2))
    family = 11 + np.arange(n, dtype=np.int32) % 4
    rng.shuffle(family)
    vertices = np.empty((n, WIDTH, 2), np.float32)
    sizes = np.empty(n, np.int32)
    for k in range(11, 15):
        idx = family == k
        p = np.stack(
            [
                np.concatenate([extension(k, j, rng) for j in range(4)])
                for _ in range(int(idx.sum()))
            ]
        )
        verify(p, half[idx])
        world = center[idx, None] + (p * half[idx, None]) @ axes[idx]
        count = p.shape[1]
        sizes[idx] = count
        vertices[idx, :count] = world
        vertices[idx, count:] = world[:, :1]
    return dict(
        pos=pos.astype(np.float32),
        vel=vel.astype(np.float32),
        quat_xyzw=np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0], np.float32), (n, 1, 4)),
        thrust=np.zeros((n, 1), np.float32),
        dt=np.float32(0.04),
        sample_id=np.arange(n),
        vertices=vertices,
        nverts=sizes,
        shape_seed=np.int32(seed),
        family=family,
        safe_center=center.astype(np.float32),
        safe_roll=roll.astype(np.float32),
        safe_half=half.astype(np.float32),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/osjg/sealed.npz"))
    out = parser.parse_args().output
    out.parent.mkdir(exist_ok=True, parents=True)
    np.savez(out, **gates())
