"""Fly the first example of each polygon on the test split and plot its actual camera stream."""

import argparse
from functools import partial
from pathlib import Path

import jax
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .actor import load
from .sim import fly, load_plans


def main() -> None:
    """Save a grid of apertures and rendered frames from the test flights."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--weights", type=Path, default=Path("flight/results/gc-rgb-nohist-long/bc-61.npz")
    )
    p.add_argument("--out", type=Path, default=Path("outputs/camera.png"))
    args = p.parse_args()
    size = 256
    plans = load_plans("trajectory/data/test.npz", size)
    fn = jax.jit(partial(fly, size=size, mode="student", domain=0.25, pictures=True))
    data = jax.device_get(fn(load(args.weights), jax.random.fold_in(jax.random.key(403), 0), plans))
    fig, axes = plt.subplots(5, 7, figsize=(12.6, 7.5), layout="constrained")
    times = [0, 6, 12, 15, 17, 21]
    for i, n in enumerate(range(4, 9)):
        ix = np.flatnonzero(data["kind"] == n)[0]
        ax = axes[i, 0]
        points = plans["vertices"][ix, :n]
        ax.fill(-points[:, 0], points[:, 1], color="#c1f1f5", ec="#077487", lw=1.5)
        ax.set(aspect="equal", xlim=(-0.28, 0.28), ylim=(-0.28, 0.28))
        ax.axis("off")
        for col, t in enumerate(times, 1):
            ax = axes[i, col]
            ax.imshow(data["rgb"][ix, t], interpolation="nearest")
            ax.axis("off")
            if not i:
                ax.set_title(f"{t * 0.04:.2f} s", color="#143c44")
        print(
            "row",
            ix,
            "edges",
            n,
            "command at t=0",
            data["action"][ix, 0],
            "success",
            data["success"][ix],
        )
    axes[0, 0].set_title("Aperture", color="#143c44")
    fig.savefig(args.out, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    main()
