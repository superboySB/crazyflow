"""Oblique approach to a physically tilted plane in world coordinates."""

from pathlib import Path

import numpy as np

from . import glass_data

ROOT = Path("outputs/incline")
SEEDS = {"train": 175823, "pilot": 217503, "test": 892005}
ENVIRONMENT = {"pilot": 9402, "test": 9403}


def basis(yaw: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """World-to-gate row axes, equivalent to the transpose of Rz(yaw) Ry(pitch)."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    return np.stack(
        [
            np.stack([cy * cp, sy * cp, -sp], 1),
            np.stack([-sy, cy, np.zeros_like(cy)], 1),
            np.stack([cy * sp, sy * sp, cp], 1),
        ],
        1,
    )


def projection(to_gate: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """A vehicle at the static witness, with world yaw/pitch zero."""
    c, s = np.cos(roll), np.sin(roll)
    rx = np.broadcast_to(np.eye(3), (len(roll), 3, 3)).copy()
    rx[:, 1, 1] = rx[:, 2, 2] = c
    rx[:, 2, 1] = s
    rx[:, 1, 2] = -s
    return (to_gate[:, 1:] @ rx) * np.array([0.07, 0.07, 0.02])


def scale(v: np.ndarray, g: np.ndarray, margin: np.ndarray) -> np.ndarray:
    """Find the exact limiting body axis or edge normal against every segment."""
    edges = np.roll(v, -1, axis=1) - v
    normal = np.stack([edges[..., 1], -edges[..., 0]], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    axes = np.stack([g[:, 1], -g[:, 0]], 1)
    axes /= np.maximum(1e-10, np.linalg.norm(axes, axis=1, keepdims=True))
    line = np.abs((normal * v).sum(-1))
    line_req = (np.abs(normal @ g).sum(-1) + margin[:, None]) / np.maximum(line, 1e-12)
    a = v @ axes
    b = np.roll(a, -1, axis=1)
    positive = np.maximum(np.minimum(a, b), -np.maximum(a, b))
    support = np.abs(axes.swapaxes(1, 2) @ g).sum(-1)
    box_req = (support[:, None, :] + margin[:, None, None]) / np.maximum(positive, 1e-12)
    return np.minimum(line_req, box_req.min(-1)).max(-1)


def plans(split: str) -> dict[str, np.ndarray]:
    """Uniformly scale each local outline to compensate for the tilted projection."""
    n = glass_data.COUNTS[split]
    d = glass_data.sample(n, SEEDS[split])
    rng = np.random.default_rng(SEEDS[split] + 1)
    yaw = np.deg2rad(rng.uniform(14.0, 34.0, n) * rng.choice([-1.0, 1.0], n))
    pitch = np.deg2rad(rng.uniform(5.0, 21.0, n) * rng.choice([-1.0, 1.0], n))
    gate = basis(yaw, pitch)
    g = projection(gate, d["safe_roll"].astype(float))
    center = d["safe_center"].astype(float)
    rel = d["vertices"].astype(float) - center[:, None, :]
    for m in np.unique(d["nverts"]):
        mask = d["nverts"] == m
        if m == glass_data.WIDTH:
            signs = np.array(
                [[i, j, k] for i in (-1.0, 1.0) for j in (-1.0, 1.0) for k in (-1.0, 1.0)]
            )
            r = np.linalg.norm(g[mask] @ signs.T, axis=1).max(-1) + d["target_margin"][mask]
            factor = r / d["disc"][mask, 2]
            d["disc"][mask, 2] = r
        else:
            factor = scale(rel[mask, :m], g[mask], d["target_margin"][mask])
        d["vertices"][mask] = center[mask, None, :] + rel[mask] * factor[:, None, None]
    d.update(to_gate=gate.astype("f"), yaw=yaw.astype("f"), pitch=pitch.astype("f"))
    return d


def prepare() -> None:
    """Build disjoint train, selection and holdout splits."""
    ROOT.mkdir(exist_ok=True, parents=True)
    for split in SEEDS:
        np.savez(ROOT / f"{split}.npz", **plans(split))


if __name__ == "__main__":
    prepare()
