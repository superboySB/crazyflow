"""Read out unobstructed patch depth from frozen features on a held-out forest."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from adapt import SOURCE
from flight import checkpoints

from crazyflow.yopo import model


@jax.jit
def encode(weights: model.State, images: jax.Array) -> jax.Array:
    """Extract the exact grid fed to the frozen trajectory head."""
    return model.backbone(*weights, images[..., None])[0]


def features(weights: model.State, x: np.ndarray) -> np.ndarray:
    """Stack cells in row-major order."""
    encoded = [np.asarray(encode(weights, batch)) for batch in np.split(x, len(x) // 16)]
    return np.concatenate(encoded).reshape(-1, 64).astype(np.float64)


def excitation(z: np.ndarray) -> float:
    """Calculate the relative excitation statistic on the entire evaluation set."""
    # CleanJepa 702caae, regularizers/sadl.py::excitation_capacity.
    relative = np.cov(z.T, ddof=0) / max(1e-6, np.mean(z**2))
    return np.linalg.slogdet(np.eye(64) + 9 * relative)[1] / (64 * np.log(10))


def ridge(x: np.ndarray, y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> float:
    """Return test R² using standardisation and regression fit on a separate map."""
    mean, std = x.mean(0), x.std(0).clip(1e-8)
    x, test_x = (x - mean) / std, (test_x - mean) / std
    beta = np.linalg.solve(x.T @ x + np.eye(64), x.T @ (y - y.mean()))
    prediction = y.mean() + test_x @ beta
    return 1 - np.mean((test_y - prediction) ** 2) / np.var(test_y)


def main() -> None:
    """Repeat held-out geometry probes for the three camera conditions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("outputs/jepa-adapt"))
    parser.add_argument("--data", type=Path, default=Path("outputs/jepa-data"))
    args = parser.parse_args()
    with (
        np.load(args.data / "forest-002.npz") as fit,
        np.load(args.data / "forest-003.npz") as test,
    ):
        depth = np.concatenate([fit["depth"], test["depth"]]).astype(np.float32) / 65535.0
    q10 = np.quantile(depth.reshape(-1, 3, 32, 5, 32), 0.1, axis=(2, 4)).ravel() * 20.0
    y1, y2 = np.split(q10, 2)
    u = np.random.default_rng(1309).random((len(depth), 6, 10))
    report = {}
    for name, file in checkpoints(args.models).items():
        weights = model.load(file)
        report[name] = {}
        for drop in (0.0, 0.25, 0.5):
            missing = (u < drop).repeat(16, 1).repeat(16, 2)
            x = np.where(missing, np.float32(1), depth)
            x1, x2 = np.split(features(weights, x), 2)
            if file == SOURCE and drop == 0.0:
                reference = x2.copy()
            metrics = dict(
                q10_r2=ridge(x1, y1, x2, y2),
                excitation=excitation(x2),
                clean_teacher_mse=float(np.mean((x2 - reference) ** 2)),
            )
            print(name, drop, metrics)
            report[name][f"{drop:g}"] = metrics
    (args.models / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
