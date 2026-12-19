"""Secondary curriculum with asymmetric apertures and a random angular density."""

import argparse
from pathlib import Path

import numpy as np


def random_shapes(n: int, seed: int) -> dict[str, np.ndarray]:
    """Sample 12 boundary rays around an elliptical core, with randomized outward notches."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(0.125, 0.198, size=n)
    h = rng.uniform(0.056, 0.110, size=n)
    yaw = np.deg2rad(rng.uniform(-63.0, 63.0, n))
    phi = np.pi / 6 * np.arange(12)[None, :] + rng.uniform(0, np.pi / 6, (n, 1))
    rays = np.stack([np.cos(phi) * w[:, None], np.sin(phi) * h[:, None]], axis=-1)
    c, s = np.cos(yaw), np.sin(yaw)
    transform = np.stack((np.stack((c, s), -1), np.stack((-s, c), -1)), 1)
    core = rays @ transform
    protrude = rng.uniform(0, 0.5, (n, 12)) * rng.integers(0, 2, (n, 12))
    hull = core * (1 + protrude[..., None])
    return {
        "vertices": hull.astype(np.float32),
        "core_vertices": core.astype(np.float32),
        "nverts": np.full(n, 12, np.int32),
        "core_nverts": np.full(n, 12, np.int32),
        "offset": rng.uniform(-0.09, 0.09, (n, 2)).astype(np.float32),
    }


def padded(v: np.ndarray, width: int) -> np.ndarray:
    """Pad with vertex zero so the final active edge always closes its polygon."""
    return np.concatenate((v, np.repeat(v[:, :1], width - v.shape[1], axis=1)), axis=1)


def main() -> None:
    """Change relative initial conditions without requiring additional expert controls."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("trajectory/data"))
    p.add_argument("--out", type=Path, default=Path("outputs/osjg/tight"))
    p.add_argument(
        "--nonconvex",
        type=Path,
        default=None,
        help="Also write a balanced curriculum, alternating original and narrow apertures",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for i, name in enumerate(("flights", "pilot")):
        with np.load(args.source / f"{name}.npz") as data:
            v = {k: data[k][:, :1] for k in ("pos", "vel")}
            v.update(random_shapes(len(v["pos"]), 8245 + i))
            v["pos"][:, 0, 1:3] -= v["offset"]
            v["sample_id"] = data["sample_id"]
        np.savez(args.out / f"{name}.npz", **v)
        if args.nonconvex:
            with np.load(args.nonconvex / f"{name}.npz") as src:
                # Use every second case of each domain and retain distinct initial IDs.
                merged = {}
                for key in (
                    "sample_id",
                    "pos",
                    "vel",
                    "vertices",
                    "nverts",
                    "core_vertices",
                    "core_nverts",
                ):
                    a, b = src[key], v[key]
                    if key in ("pos", "vel"):
                        a = a[:, :1]
                    if key.endswith("vertices"):
                        width = max(a.shape[1], b.shape[1])
                        a = padded(a, width)
                        b = padded(b, width)
                    merged[key] = a.copy()
                    merged[key][1::2] = b[1::2]
            np.savez(args.out / f"balanced-{name}.npz", **merged)


if __name__ == "__main__":
    main()
