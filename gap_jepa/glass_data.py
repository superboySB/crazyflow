"""Metric triangle, circular bore, square, convex shard and fractured aperture scenes."""

from pathlib import Path

import numpy as np

NAMES = ("triangle", "circle", "square", "convex", "concave")
SEEDS = {"train": 859355, "pilot": 689433, "test": 753422}
ENVIRONMENT = {"pilot": 8402, "test": 8403}
COUNTS = {"train": 30720, "pilot": 2560, "test": 2560}
WIDTH = 24
ROOT = Path("outputs/glass")


def fit(v: np.ndarray, clearance: np.ndarray) -> np.ndarray:
    """Uniform scale for target SAT clearance to a centred 140 x 40 mm projection."""
    w = np.roll(v, -1, axis=1)
    e = w - v
    n = np.stack([e[..., 1], -e[..., 0]], -1) / np.linalg.norm(e, axis=-1, keepdims=True)
    # For each line segment, the separating axis may be its normal or a box axis.
    line = np.abs((n * v).sum(-1, keepdims=True))
    along = np.maximum(np.minimum(v, w), -np.maximum(v, w))
    extent = np.abs(n) @ np.array([0.07, 0.02])
    cost = np.stack([extent, np.full_like(extent, 0.07), np.full_like(extent, 0.02)], axis=-1)
    ratio = (cost + clearance[:, None, None]) / np.maximum(np.concatenate((line, along), -1), 1e-9)
    return v * ratio.min(-1).max(-1)[:, None, None]


def local(rng: np.random.Generator, count: int, kind: int, vertices: int) -> np.ndarray:
    """Sample the aperture boundary itself, with no hull or template for scoring."""
    u = rng.uniform
    if kind == 0:
        v = np.tile(np.array([[-1.0, -0.49], [1.0, -0.49], [0.0, 1.19]]), (count, 1, 1))
        v[:, 2, 0] = u(-0.30, 0.30, count)
        v[:, 2, 1] = u(1.0, 1.42, count)
        return v
    if kind == 2:
        return np.tile(
            np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]), (count, 1, 1)
        )
    k = np.arange(vertices)[None, :]
    if kind == 1:
        a = 2 * np.pi / vertices * np.broadcast_to(k, (count, vertices))
        return np.stack((np.cos(a), np.sin(a)), -1)
    # A cyclic polygon remains strictly convex after the shear. For broken edges,
    # independent inward radial cuts create genuine reflex vertices on both sides.
    a = (k + u(-0.27, 0.27, (count, vertices))) * 2 * np.pi / vertices
    radius = np.ones_like(a)
    if kind == 4:
        radius = u(0.85, 1.15, a.shape)
        for angle in (np.pi * 0.5, np.pi * 1.5):
            ids = np.abs(a - angle - u(-0.28, 0.28, (count, 1))).argmin(-1)
            radius[np.arange(count), ids] = u(0.34, 0.53, count)
        radius[:, 0] = u(0.58, 0.94, count)
    else:
        a += u(-0.65, 0.65, (count, 1))
    v = radius[..., None] * np.stack([np.cos(a), np.sin(a)], -1)
    v[:, :, 1] *= u(0.43, 0.86, (count, 1)) if kind == 3 else u(0.60, 0.97, (count, 1))
    v[:, :, 0] += v[:, :, 1] * u(-0.31, 0.31, (count, 1))
    return v


def plans(split: str = "pilot") -> dict[str, np.ndarray]:
    """Generate independent initial states and unfiltered openings in metres."""
    return sample(COUNTS[split], SEEDS[split])


def sample(n: int, seed: int) -> dict[str, np.ndarray]:
    """Use an explicit draw for additional independent geometries."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    pos = u([-2.0, -0.4, -0.3], [-1.5, 0.4, 0.3], (n, 1, 3))
    vel = u([1.8, -0.2, -0.2], [2.2, 0.2, 0.2], (n, 1, 3))
    center = u(-0.075, 0.075, (n, 2))
    phi = np.deg2rad(u(-56, 56, n))
    kind = np.arange(n) % 5
    phi[kind == 1] = 0.0
    phi[kind == 2] *= 45.0 / 56.0
    margin = u(0.012, 0.035, n)
    nverts = np.choose(kind, [3, WIDTH, 4, rng.integers(5, 10, n), rng.integers(10, 16, n)])
    c, s = np.cos(phi), np.sin(phi)
    basis = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], 1)
    disc = np.zeros((n, 3))
    v = np.zeros((n, WIDTH, 2))
    for k in range(5):
        for m in np.unique(nverts[kind == k]):
            ids = np.flatnonzero((kind == k) & (nverts == m))
            a = local(rng, len(ids), k, int(m))
            if k == 1:
                r = np.hypot(0.07, 0.02) + margin[ids]
                a *= r[:, None, None]
                disc[ids, :2] = center[ids]
                disc[ids, 2] = r
            else:
                a = fit(a, margin[ids])
            a = center[ids, None, :] + a @ basis[ids]
            v[ids, :m] = a
            v[ids, m:] = a[:, :1]
    return dict(
        pos=pos.astype("f"),
        vel=vel.astype("f"),
        vertices=v.astype("f"),
        nverts=nverts.astype(np.int32),
        disc=disc.astype("f"),
        family=kind.astype(np.int32),
        sample_id=np.arange(n),
        shape_seed=np.int32(seed),
        safe_center=center.astype("f"),
        safe_roll=phi.astype("f"),
        target_margin=margin.astype("f"),
    )


def prepare() -> None:
    """Write the three archives in a fresh Docker workspace."""
    ROOT.mkdir(exist_ok=True, parents=True)
    for split in SEEDS:
        data = plans(split)
        np.savez(ROOT / f"{split}.npz", **data)


if __name__ == "__main__":
    prepare()
