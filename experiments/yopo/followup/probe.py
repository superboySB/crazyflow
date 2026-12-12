"""Read out clean local depth with an independent forest for testing."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
import torch
from collapse_study.regularizers import _relative_excitation_capacity_fraction
from flight import paths

from crazyflow.yopo import model


@jax.jit
def grid(weights: model.State, image: jax.Array) -> jax.Array:
    """Extract pre-head features without the projection or prediction MLP."""
    return model.backbone(*weights, image[..., None])[0]


def probe(h: np.ndarray, y: np.ndarray) -> dict:
    """Standardize features and fit ridge regression on map 2, then score on map 3."""
    train, test = np.split(h.astype(np.float64), 2)
    targets, actual = np.split(y, 2)
    mean = train.mean(0)
    scale = train.std(0).clip(1e-8)
    x = (train - mean) / scale
    w = np.linalg.solve(x.T @ x + np.eye(64), x.T @ (targets - targets.mean()))
    residual = (test - mean) / scale @ w + targets.mean() - actual
    c, centered = _relative_excitation_capacity_fraction(
        torch.tensor(test, dtype=torch.float32)[:, None], snr=9.0, eps=1e-6
    )
    return dict(
        r2=1.0 - np.mean(residual**2) / np.var(actual),
        mae_m=np.abs(residual).mean(),
        excitation=c.item(),
        centered=centered.item(),
    )


def main() -> None:
    """Apply identical image masks at each noise level to every fixed model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("outputs/yopo-official"))
    parser.add_argument("--data", type=Path, default=Path("outputs/jepa-data"))
    args = parser.parse_args()
    inputs = []
    for m in (2, 3):
        with np.load(args.data / f"forest-{m:03d}.npz") as data:
            inputs.append(data["depth"].astype(np.float32) / 65535.0)
    depth = np.concatenate(inputs)
    y = np.quantile(depth.reshape(-1, 3, 32, 5, 32), 0.10, axis=(2, 4)).ravel() * 20.0
    u = np.random.default_rng(5067).random((len(depth), 6, 10))
    report = {}
    for name, file in paths(args.models).items():
        weights = model.load(file)
        report[name] = {}
        for drop in (0.0, 0.5, 0.65):
            mask = (u < drop).repeat(16, 1).repeat(16, 2)
            image = np.where(mask, np.float32(1.0), depth)
            values = [
                np.asarray(grid(weights, block)) for block in np.split(image, len(image) // 16)
            ]
            features = np.concatenate(values).reshape(-1, 64)
            metrics = probe(features, y)
            print(name, drop, metrics)
            report[name][f"{drop:g}"] = metrics
    (args.models / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
