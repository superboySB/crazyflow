"""Blind branch apertures drawn directly in the local frame of a traversable core."""

import argparse
from pathlib import Path

import numpy as np

from .sealed import verify
from .sealed2 import check_kernel

N = 2048
SEED = 426058
ENVIRONMENT = 4403
NAMES = ("thin-neck", "long-boom", "antlers", "switchback")
WIDTH = 32


def branch(kind: int, rng: np.random.Generator) -> np.ndarray:
    """Trace an outward branch from left to right along one long edge of the core.

    Horizontal distances below are relative to the randomly located neck.
    Each distinct arm occupies its own exterior half-plane.
    """
    u = rng.uniform
    h = u(0.43, 0.83)
    w = u(0.07, 0.145)
    if kind == 19:
        # Thin waist and wide shouldered lobe, cut diagonally at the crown.
        w = u(0.043, 0.085)
        a, b = u(0.33, 0.67, 2)
        t = h + u(0.67, 1.22)
        pts = [
            (-w, 0),
            (-w, h),
            (-a, h),
            (-a, t - 0.24),
            (-a + 0.21, t),
            (b - 0.21, t),
            (b, t - 0.24),
            (b, h),
            (w, h),
            (w, 0),
        ]
    elif kind == 20:
        # Cantilever with a slanting shoe, longer than the half-width of the core.
        end, t = u(1.21, 1.85), h + u(0.33, 0.61)
        pts = [
            (-w, 0),
            (-w, t),
            (end - 0.12, t),
            (end + 0.06, t - 0.18),
            (end, h - 0.19),
            (end - 0.15, h),
            (w, h),
            (w, 0),
        ]
    elif kind == 21:
        # Bifurcated arm with two unequal prongs, widely separated by a recess.
        a, b = u(0.39, 0.78, 2)
        t = h + u(0.30, 0.58)
        left, right = t + u(0.43, 1.07, 2)
        pts = [
            (-w, 0),
            (-w, h),
            (-a, h),
            (-a, left),
            (-a + 0.15, left),
            (-a + 0.23, t),
            (b - 0.23, t),
            (b - 0.15, right),
            (b, right),
            (b, h),
            (w, h),
            (w, 0),
        ]
    elif kind == 22:
        # Offset switchback: ascend, reach across, ascend again, turn back.
        a, b = u(0.32, 0.73), u(0.62, 1.12)
        bridge = h + u(0.30, 0.51)
        lip = bridge + u(0.32, 0.64)
        cap = lip + u(0.37, 0.62)
        pts = [
            (-w, 0),
            (-w, bridge),
            (b - 0.19, bridge),
            (b - 0.19, lip),
            (-a, lip),
            (-a - 0.11, lip + 0.18),
            (-a, cap),
            (b - 0.13, cap),
            (b, cap - 0.16),
            (b, h + 0.14),
            (b - 0.16, h),
            (w + 0.08, h),
            (w, h - 0.14),
            (w, 0),
        ]
    else:
        raise ValueError("Unknown branch family")
    p = np.asarray(pts, dtype=np.float64)
    p[:, 0] += u(-0.55, 0.55) + u(-0.22, 0.22) * p[:, 1]
    if rng.random() < 0.5:
        p = p[::-1].copy()
        p[:, 0] *= -1
    return p


def outline(kind: int, rng: np.random.Generator) -> np.ndarray:
    """Attach independent outward branches without changing the central rectangle."""
    lower, upper = branch(kind, rng), branch(kind, rng)
    lower[:, 1] = -1 - lower[:, 1]
    upper[:, 1] += 1
    return np.vstack(([-1, -1], lower, [1, -1], [1, 1], upper[::-1], [-1, 1]))


def gates(n: int = N, seed: int = SEED) -> dict[str, np.ndarray]:
    """Draw all starts once. Geometry checks abort on error and never resample."""
    if n <= 0 or n % 4:
        raise ValueError("Need equal counts for four families")
    rng = np.random.default_rng(seed)
    pos = rng.uniform([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = rng.uniform([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = rng.uniform(-0.085, 0.085, (n, 2))
    roll = np.deg2rad(rng.uniform(-55.0, 55.0, n))
    c, s = np.cos(roll), np.sin(roll)
    axes = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), 1)
    half = rng.uniform([0.132, 0.058], [0.182, 0.092], (n, 2))
    family = 19 + np.arange(n, dtype=np.int32) % 4
    rng.shuffle(family)
    vertices = np.empty((n, WIDTH, 2), np.float32)
    sizes = np.empty(n, np.int32)
    gap = np.empty(n, np.float32)
    for kind in range(19, 23):
        select = family == kind
        p = np.stack([outline(kind, rng) for _ in range(int(select.sum()))])
        verify(p, half[select])
        world = center[select, None] + (p * half[select, None]) @ axes[select]
        count = p.shape[1]
        sizes[select] = count
        vertices[select, :count] = world
        vertices[select, count:] = world[:, :1]
        gap[select] = check_kernel(world)
    if not (gap > 0.1).all() or np.any((half - [0.07, 0.02]) < 0.03):
        raise ValueError("Insufficient concavity or central clearance")
    return dict(
        pos=pos.astype(np.float32),
        vel=vel.astype(np.float32),
        quat_xyzw=np.broadcast_to(np.array([0, 0, 0, 1], np.float32), (n, 1, 4)),
        thrust=np.zeros((n, 1), np.float32),
        dt=np.float32(0.04),
        sample_id=np.arange(n),
        vertices=vertices,
        nverts=sizes,
        shape_seed=np.int32(seed),
        family=family,
        safe_center=center.astype(np.float32),
        safe_roll=roll.astype(np.float32),
        base_half=half.astype(np.float32),
        kernel_gap=gap,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/osjg/sealed3.npz"))
    path = parser.parse_args().output
    path.parent.mkdir(parents=True, exist_ok=True)
    data = gates()
    np.savez(path, **data)
    print(path, np.unique(data["nverts"], return_counts=True), float(data["kernel_gap"].min()))
