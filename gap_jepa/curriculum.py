"""Procedural side pockets, trapezoidal lobes and narrow tilted ellipse mixtures."""

import argparse
from pathlib import Path

import numpy as np

from .tight import padded
from .wings import wings

VERTICES = 16


def pockets(n: int, seed: int) -> dict[str, np.ndarray]:
    """Compose independently sampled training gaps while retaining a conservative centre."""
    rng = np.random.default_rng(seed)
    base = wings(n, seed + 3257)
    v = padded(base["vertices"], VERTICES)
    # Keep roughly half the wing distribution and add two independently located
    # overhangs. These may be on adjacent walls or on opposite ones.
    index = np.flatnonzero(rng.random(n) < 0.52)
    m = len(index)
    corners = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    length = rng.uniform([0.122, 0.052], [0.202, 0.119], (m, 2))
    ang = np.deg2rad(rng.uniform(-64.0, 64.0, m))
    c, s = np.cos(ang), np.sin(ang)
    axes = np.stack((np.stack([c, s], -1), np.stack([-s, c], -1)), 1)
    anchors = corners * length[:, None, :] @ axes
    u = rng.random(m)
    adjacent = u < 0.34
    positions = rng.choice(4, m, p=[0.49, 0.07, 0.34, 0.10])
    second = (positions + 1 + np.int32(~adjacent)) % 4
    side = np.stack([np.minimum(positions, second), np.maximum(positions, second)], 1)
    halfwidth = rng.uniform(0.125, 0.34, (m, 2, 1))
    center = halfwidth + 0.025 + rng.random((m, 2, 1)) * (0.95 - 2 * halfwidth)
    height = rng.uniform(0.55, 1.85, (m, 2, 1)) * np.where(side[..., None] % 2 == 0, 1.0, 0.5)
    t = np.array([-1.0, -0.98, -0.52, 0.45, 0.97, 1.0]) * halfwidth
    t[:, :, [0, 5]] *= rng.uniform(0.37, 1.03, (m, 2, 1))
    t += center
    h = height * np.array([0.0, 0.68, 1.0, 1.0, 0.69, 0.0]) * rng.uniform(0.75, 1.17, (m, 2, 6))
    starts = anchors[np.arange(m)[:, None], side]
    d = anchors[np.arange(m)[:, None], (side + 1) % 4] - starts
    normals = starts + 0.5 * d
    q = (
        starts[:, :, None, :]
        + t[..., None] * d[:, :, None, :]
        + h[..., None] * normals[:, :, None, :]
    )
    p = np.empty((m, VERTICES, 2))
    for k in range(4):
        j = k + 6 * (side < k).sum(1)
        p[np.arange(m), j] = anchors[:, k]
    for k in (0, 1):
        j = side[:, k] + 1 + 6 * k
        p[np.arange(m)[:, None], j[:, None] + np.arange(6)] = q[:, k]
    v[index] = p
    base["vertices"] = v
    base["nverts"][index] = VERTICES
    base["core_vertices"][index, :4] = anchors
    base["core_vertices"][index, 4:] = anchors[:, :1]
    base["core_nverts"][index] = 4
    pos = rng.uniform([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    angle = rng.uniform(-0.105, 0.105, (n, 2))
    pos[:, 0, 1:] -= angle
    vel = rng.uniform([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    base.update(
        offset=angle.astype(np.float32),
        pos=pos.astype(np.float32),
        vel=vel.astype(np.float32),
        sample_id=np.arange(n),
    )
    return base


def verify(data: dict[str, np.ndarray]) -> None:
    """Check CCW winding, nonadjacent segment collisions and a conservative inner witness."""

    def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    for k in (12, 16):
        mask = data["nverts"] == k
        if not mask.any():
            continue
        v = data["vertices"][mask, :k].astype(np.float64)
        e = np.roll(v, -1, axis=1) - v
        if np.any(cross(v, e).sum(1) <= 0) or np.min(np.linalg.norm(e, axis=-1)) < 1.0e-6:
            raise ValueError("Degenerate edge or incorrect winding")
        for i, j in zip(*np.triu_indices(k, 2), strict=True):
            if j - i == k - 1:
                continue
            a, b = e[:, i], e[:, j]
            d = v[:, j] - v[:, i]
            hit = (cross(a, d) * cross(a, d + b) <= 0) & (cross(b, -d) * cross(b, a - d) <= 0)
            hi = np.maximum(v[:, i], v[:, i] + a)
            lo = np.minimum(v[:, i], v[:, i] + a)
            hit &= (
                (hi >= np.minimum(v[:, j], v[:, j] + b)) & (lo <= np.maximum(v[:, j], v[:, j] + b))
            ).all(1)
            if hit.any():
                raise ValueError("Self-intersection in generated curriculum")
    # The hidden polygon's inradius may be smaller than the horizontal
    # footprint. Align the wide body axis with a side or the ellipse's long axis.
    core = data["core_vertices"]
    edge = core[:, 1] - core[:, 0]
    cov = core.transpose(0, 2, 1) @ core
    long_axis = np.linalg.eigh(cov)[1][:, :, -1]
    long_axis = np.where((data["core_nverts"] == 4)[:, None], edge, long_axis)
    long_axis /= np.linalg.norm(long_axis, axis=-1, keepdims=True)
    short_axis = np.stack((-long_axis[:, 1], long_axis[:, 0]), -1)
    for k in (4, 12):
        m = data["core_nverts"] == k
        poly = core[m, :k]
        e = np.roll(poly, -1, axis=1) - poly
        offset = cross(poly, e)
        bound = 0.07 * np.abs(cross(long_axis[m, None], e)) + 0.02 * np.abs(
            cross(short_axis[m, None], e)
        )
        if not np.all(offset > bound):
            raise ValueError("Unsafe static body witness")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, default=Path("outputs/osjg/pockets"))
    a.add_argument("--train-seed", type=int, default=59831)
    args = a.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, n, seed in (("flights", 32768, args.train_seed), ("pilot", 1024, 59832)):
        data = pockets(n, seed)
        verify(data)
        np.savez(args.out / f"{name}.npz", **data)
