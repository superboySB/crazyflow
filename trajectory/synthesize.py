"""Generate offline polygon-gate flights with the pinned GCOPTER C++ adapter."""

import argparse
import ctypes
import functools
import multiprocessing
from collections.abc import Callable
from pathlib import Path

import numpy as np


@functools.lru_cache
def _solver(lib: str) -> Callable[[np.ndarray, np.ndarray, int, np.ndarray], float]:
    """Load the native spline solver once per worker and library path."""
    solve = ctypes.CDLL(str(Path(lib).resolve())).solve
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    solve.argtypes = [array, array, ctypes.c_int, array]
    solve.restype = ctypes.c_double
    return solve


def aperture(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return 4–8 CCW points (y,z) in metres and the corresponding halfspaces."""
    n = rng.integers(4, 9)
    widths = rng.uniform([0.165, 0.105], [0.23, 0.15])
    if n == 4:
        points = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * widths
    else:
        angles = (np.arange(n) + rng.uniform(-0.10, 0.10, n)) * (2 * np.pi / n)
        points = np.stack([np.cos(angles), np.sin(angles)], axis=1) * widths * 1.16
    roll = rng.uniform(-np.pi / 3, np.pi / 3)
    c, s = np.cos(roll), np.sin(roll)
    points = points @ np.array([[c, s], [-s, c]])
    delta = np.roll(points, -1, axis=0) - points
    normals = np.stack([delta[:, 1], -delta[:, 0]], axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    bounds = np.sum(normals * points, axis=1)
    return points, np.column_stack([normals, bounds])


def clearance(path: np.ndarray, edges: np.ndarray) -> float:
    """Minimum oriented-box clearance at all ticks overlapping the wall, in metres."""
    x, y, z, w = path[:, 9:13].T
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    ).transpose(2, 0, 1)
    half = [0.07, 0.07, 0.02]
    overlap = np.abs(path[:, 0]) <= np.abs(rot[:, 0]) @ half + 0.01 * 0.14 / 0.34
    if not overlap.any():
        return -np.inf
    normals = edges[:, :2]
    support = np.abs(normals @ rot[overlap, 1:]) @ half
    return (edges[:, 2] - path[overlap, 1:3] @ normals.T - support).min()


def generate(i: int, *, lib: str, seed: int) -> dict[str, np.ndarray | int | float] | str:
    """Return a sampled flight or the first reason its candidate was rejected."""
    rng = np.random.default_rng([seed, i])
    initial = rng.uniform([-2, -0.4, -0.3, 1.8, -0.2, -0.2], [-1.5, 0.4, 0.3, 2.2, 0.2, 0.2])
    points, edges = aperture(rng)
    path = np.empty((193, 17))
    duration = _solver(lib)(initial, edges, len(points), path)
    if duration <= 0:
        return "planner"
    if not np.isfinite(path).all() or path[-1, 0] <= 0.25 or (path[:, 2] < -1.4).any():
        return "state"
    if (
        (path[:, 16] < 0).any()
        or (path[:, 16] > 0.7753).any()
        or np.linalg.norm(path[:, 13:16], axis=1).max() > 6
    ):
        return "controls"
    margin = clearance(path, edges)
    if margin <= 0:
        return "collision"
    vertices = np.tile(points[:1], (8, 1))
    vertices[: len(points)] = points
    return {
        "sample_id": i,
        "vertices": vertices,
        "nverts": len(points),
        "margin": margin,
        "duration": duration,
        "pos": path[::6, :3],
        "vel": path[::6, 3:6],
        "acc": path[::6, 6:9],
        "quat_xyzw": path[::6, 9:13],
        "omega": path[::6, 13:16],
        "thrust": path[::6, 16],
    }


def main() -> None:
    """Collect feasible trajectories in candidate order and write one NPZ split."""
    p = argparse.ArgumentParser()
    p.add_argument("--lib", default="gcopter.so")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    solve = functools.partial(generate, lib=args.lib, seed=args.seed)
    rows, failures = [], {}
    with multiprocessing.Pool(args.workers) as pool:
        for result in pool.imap(solve, range(args.count * 10), chunksize=8):
            if isinstance(result, str):
                failures[result] = failures.get(result, 0) + 1
            else:
                rows.append(result)
                if len(rows) == args.count:
                    break
    print(f"retained={len(rows)} failures={failures}")
    if len(rows) != args.count:
        raise RuntimeError("Not enough feasible flights")
    data = {
        k: np.asarray(
            [r[k] for r in rows], dtype=np.int32 if k in ("nverts", "sample_id") else np.float32
        )
        for k in rows[0]
    }
    np.savez(args.output, **data, dt=np.float32(0.04), seed=args.seed)


if __name__ == "__main__":
    main()
