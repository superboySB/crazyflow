"""Build both training panels from the archived experiment logs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def training(root, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.subplots_adjust(left=0.082, right=0.98, top=0.815, bottom=0.10, hspace=0.54, wspace=0.19)
    ink = "#132e41"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig.text(
        0.039,
        0.93,
        "Flycrane   /   Learning to hold a six-axis pose",
        size=18,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.039,
        0.882,
        "Seed 17 (MAPPO) and example CEM seed 43     •     Independent scales by method     •     Shaded dots show validation",
        size=11,
        color="#486076",
    )
    for a in axes.flat:
        a.grid(True, color="#e1e7ec")
        a.spines[:].set_visible(False)
        a.tick_params(colors="#4b6479", length=0, pad=5)
    colors = ["#aa4b19", "#087978", "#4d55a3"]
    for i, (recipe, name, n) in enumerate(
        [
            ("orig", "Original 4,096", 4096),
            ("fast", "Tuned 2,048", 2048),
            ("wide", "Tuned 4,096", 4096),
        ]
    ):
        reader = EventAccumulator(
            str(root / "logs" / recipe), size_guidance={"scalars": 0}
        ).Reload()
        records = reader.Scalars("Episode / Total timesteps (mean)")
        x = np.array([r.step for r in records]) * n * 1e-6
        y = np.array([r.value for r in records])
        axes[0, 0].plot(x, y, alpha=0.3, color=colors[i], lw=0.8)
        m = min(15, len(y))
        axes[0, 0].plot(
            x[m - 1 :],
            np.convolve(y, np.ones(m) / m, mode="valid"),
            color=colors[i],
            label=name,
            lw=2,
        )
        with (root / ("wide.csv" if recipe == "wide" else "selection.csv")).open() as f:
            valid = [r for r in csv.DictReader(f) if r["recipe"] == recipe]
        vx = np.array([int(r["updates"]) for r in valid]) * 128 * n * 1e-6
        vy = [float(r["reward"]) for r in valid]
        axes[0, 1].plot(vx, vy, "o-", ms=5, alpha=0.85, color=colors[i], label=name)
        index = [int(r["selected"]) for r in valid].index(1)
        axes[0, 1].scatter(vx[index], vy[index], s=120, facecolors="none", edgecolors=ink, zorder=5)
    for i, n in enumerate((4096, 2048)):
        group = root / "models" / f"design{n}"
        history = [json.loads(row) for row in (group / "scores.jsonl").read_text().splitlines()]
        x = np.arange(1, len(history) + 1) * 640 * n * 1e-6
        for a, k, scale in [(axes[1, 0], "return", 1), (axes[1, 1], "target", 100)]:
            a.plot(
                x,
                [row["train_" + k] * scale for row in history],
                color=colors[i],
                lw=2,
                label=f"Search {n:,}",
            )
            verified = [row for row in history if "valid_" + k in row]
            a.scatter(
                [r["generation"] * 640 * n * 1e-6 for r in verified],
                [r["valid_" + k] * scale for r in verified],
                color=colors[i],
                alpha=0.7,
                zorder=5,
            )
    for a, title in zip(
        axes.flat,
        [
            "MAPPO    /    Mean episode steps, 15-bin average",
            "MAPPO    /    Validation return at 20 s",
            "CEM    /    Mean return at 6.4 s",
            "CEM    /    Target and survival at 6.4 s (%)",
        ],
        strict=True,
    ):
        a.set_title(title, loc="left", fontsize=12, weight="bold", color=ink, pad=10)
        a.set_xlabel("Training environment steps (million)", color=ink)
        a.legend(frameon=False, fontsize=9)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--out", type=Path, default=Path("outputs/learning.png"))
    a = p.parse_args()
    training(a.root, a.out)
