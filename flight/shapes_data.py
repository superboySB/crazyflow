"""Generate nested non-convex apertures around the released GCOPTER trajectories."""

import argparse
from pathlib import Path

import numpy as np

FAMILIES = ("tooth", "shoulder", "offset", "saw", "fork", "cap")
WIDTH = 24


def polygon(core: np.ndarray, family: int, rng: np.random.Generator) -> np.ndarray:
    """Disjoint edge wedges guarantee a simple boundary containing the original opening."""
    n = len(core)
    # Two profiles (fork and cap) are reserved for held-out evaluation.
    count = [3, 3, 1, 4, 2, 2][family]
    use = rng.choice(n, size=count, replace=False)
    points = []
    for i, a in enumerate(core):
        points.append(a)
        if i not in use:
            continue
        b = core[(i + 1) % n]
        left = rng.uniform(0.10, 0.22)
        right = rng.uniform(0.78, 0.90)
        h = rng.uniform(0.22, 0.56)
        if family == 0:
            shape = [(left, 0), (0.5, h), (right, 0)]
        elif family == 1:
            shape = [(left, 0), (0.33, h), (0.67, h), (right, 0)]
        elif family == 2:
            shape = [(0.08, 0), (0.25, 1.6 * h), (0.58, 1.3 * h), (0.76, 0)]
        elif family == 3:
            shape = [(0.12, 0), (0.54, h), (0.72, 0)]
        elif family == 4:
            shape = [(0.06, 0), (0.28, h), (0.50, 0), (0.72, h), (0.94, 0)]
        else:
            shape = [
                (0.11, 0),
                (0.17, h * 0.68),
                (0.32, h * 0.91),
                (0.50, h),
                (0.68, h * 0.91),
                (0.83, h * 0.68),
                (0.89, 0),
            ]
        for t, g in shape:
            points.append((a * (1.0 - t) + b * t) * (1.0 + g))
    v = np.array(points, dtype=np.float32)
    if len(v) > WIDTH:
        raise ValueError("Too many vertices")
    return v


def make(source: Path, output: Path, seed: int, heldout: bool) -> None:
    """Copy the plan fields unchanged. Core vertices are for offline supervision only."""
    with np.load(source) as source_data:
        data = dict(source_data)
    n = len(data["vertices"])
    v = np.empty((n, WIDTH, 2), dtype=np.float32)
    sizes = np.empty(n, dtype=np.int32)
    rng = np.random.default_rng(seed)
    family = np.arange(n, dtype=np.int32) % (2 if heldout else 4) + (4 if heldout else 0)
    rng.shuffle(family)
    for i in range(n):
        core = data["vertices"][i, : data["nverts"][i]]
        p = polygon(core, family[i], rng)
        sizes[i] = len(p)
        v[i, : len(p)] = p
        v[i, len(p) :] = p[0]
    data["core_vertices"] = data["vertices"]
    data["core_nverts"] = data["nverts"]
    data.update(vertices=v, nverts=sizes, family=family, shape_seed=np.int32(seed))
    np.savez(output, **data)
    print(output, n, np.bincount(family), flush=True)


def main() -> None:
    """Write independently seeded train/pilot/test gates with matched initial conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("trajectory/data"))
    parser.add_argument("--out", type=Path, default=Path("outputs/shapes"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for offset, tag in enumerate(["flights", "pilot", "test", "heldout"]):
        src = "test" if tag == "heldout" else tag
        make(args.source / f"{src}.npz", args.out / f"{tag}.npz", 5831 + offset, tag == "heldout")


if __name__ == "__main__":
    main()
