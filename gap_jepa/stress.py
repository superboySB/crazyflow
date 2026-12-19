"""Generate a zero-shot set with off-centre, radially irregular apertures."""

import argparse
from pathlib import Path

import numpy as np

SIZE = 20
SEED = 653921


def stars(n: int, seed: int = SEED) -> dict[str, np.ndarray]:
    """Return tilted, shifted, star-shaped simple polygons with an inscribed safe region."""
    rng = np.random.default_rng(seed)
    center = rng.uniform(-0.085, 0.085, (n, 2))
    angle = rng.uniform(-55.0, 55.0, size=n) * np.pi / 180.0
    c, s = np.cos(angle), np.sin(angle)
    axes = np.stack((np.stack([c, s], -1), np.stack([-s, c], -1)), axis=1)
    length = rng.uniform([0.142, 0.065], [0.185, 0.095], (n, 2))
    # Consecutive, ordered angular sectors stay narrower than 1.5/20 turns.
    phi = 2 * np.pi * (np.arange(SIZE)[None, :] + rng.uniform(-0.22, 0.22, (n, SIZE))) / SIZE
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    phi += phase
    dirs = np.stack((np.cos(phi), np.sin(phi)), -1)
    radius = rng.uniform(0.93, 1.17, (n, SIZE))
    radius[:, 1::2] += rng.uniform(0.12, 0.46, (n, SIZE // 2))
    world = center[:, None, :] + (dirs * radius[..., None] * length[:, None, :]) @ axes
    # For every ray the radial extent is at least .93 cos(pi*1.44/20)
    # in unit-ellipse coordinates. The entire 70x20 mm aligned box shadow fits.
    witness = np.linalg.norm(np.array([0.07, 0.02]) / length, axis=1)
    if np.max(witness) >= 0.93 * np.cos(np.pi * 1.44 / SIZE):
        raise ValueError("Invalid witness")
    return {
        "vertices": world.astype(np.float32),
        "nverts": np.full(n, SIZE, np.int32),
        "family": np.full(n, 6, np.int32),
        "shape_seed": np.array(seed, np.int32),
        "safe_center": center.astype(np.float32),
        "safe_roll": angle.astype(np.float32),
        "safe_axes": length.astype(np.float32),
    }


def main() -> None:
    """Retain IDs and initial conditions. No corresponding privileged trajectory is used."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("trajectory/data/test.npz"))
    p.add_argument("--output", type=Path, default=Path("outputs/osjg/stress.npz"))
    args = p.parse_args()
    with np.load(args.source) as f:
        plans = {key: f[key] for key in ("sample_id", "dt", "pos", "vel", "thrust", "quat_xyzw")}
    # Student rollout uses only t=0 position and velocity. Disallow a teacher replay.
    for name in ("pos", "vel", "thrust", "quat_xyzw"):
        plans[name] = plans[name][:, :1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **plans, **stars(len(plans["sample_id"])))


if __name__ == "__main__":
    main()
