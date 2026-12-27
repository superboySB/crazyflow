"""Compare complete first episodes, without pooling CEM training seeds as new targets."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

GROUPS = {
    "orig": "Original MAPPO · short",
    "fast": "Tuned MAPPO · 2,048",
    "wide": "Tuned MAPPO · 4,096",
    "geometric": "Initial feedback",
    "design2048": "CEM · 2,048",
    "design4096": "CEM · 4,096",
}
MASSES = [1.2, 1.4, 1.6]
INK = "#132f41"
TEAL = "#087978"
CLAY = "#b75b2b"


def calculate(path):
    with path.open() as f:
        source = list(csv.DictReader(f))
    data = {(row["policy"], float(row["mass"])): row for row in source}
    if len(data) != 28 or len(source) != 28:
        raise ValueError("Expected each of 28 evaluations exactly once")
    for group in GROUPS:
        seeds = ("", "-s17", "-s89") if group.startswith("design") else ("",)
        for mass in MASSES:
            if group == "orig" and mass != 1.4:
                continue
            rows = [data[group + suffix, mass] for suffix in seeds]
            row = dict(policy=group, mass=mass, seeds=len(seeds))
            for metric in ("alive", "success", "strict", "reward", "median_m", "median_rad"):
                values = np.array([float(r[metric]) for r in rows])
                if metric in ("alive", "success", "strict"):
                    values *= 100 / 1024
                row[metric] = float(values.mean())
                row[metric + "_min"] = float(values.min())
                row[metric + "_max"] = float(values.max())
            yield row


def chart(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 5.2))
    fig.subplots_adjust(top=0.74, bottom=0.17, left=0.20, right=0.965, wspace=0.20)
    fig.text(
        0.04,
        0.898,
        "Flycrane    /    Holdout performance by payload mass",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.818,
        "1,024 shared targets per evaluation.  Dots show means, lines span training seeds.  The short run used 1.4 kg only.",
        fontsize=11,
        color=INK,
    )
    for j, (ax, mass) in enumerate(zip(axes, MASSES, strict=True)):
        ax.set_xlim(-4, 104)
        ax.set_ylim(-0.5, len(GROUPS) - 0.5)
        ax.set_xticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
        ax.set_yticks(range(len(GROUPS)), list(GROUPS.values())[::-1] if j == 0 else [])
        ax.set_title(f"{mass:.1f} kg", loc="left", fontweight="bold", size=13, color=INK, pad=8)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e1e6eb", linewidth=0.8)
        ax.tick_params(length=0, pad=5, labelsize=10, colors=INK)
        for y, name in enumerate(reversed(GROUPS)):
            if y % 2 == 0:
                ax.axhspan(y - 0.47, y + 0.47, color="#f2f6f7", zorder=0)
            row = data.get((name, mass))
            if row is None:
                ax.text(0, y, "Not run", va="center", color="#647581", size=10)
                continue
            for dy, key, color in [(0.135, "success", TEAL), (-0.135, "strict", CLAY)]:
                ax.plot(
                    [row[key + "_min"], row[key + "_max"]],
                    [y + dy, y + dy],
                    lw=2,
                    color=color,
                    zorder=3,
                )
                ax.scatter(row[key], y + dy, s=42, color=color, zorder=4)
    legend = [
        Line2D([], [], color=color, marker="o", lw=0, label=label)
        for color, label in [
            (TEAL, "Position < 0.30 m and attitude < 0.40 rad"),
            (CLAY, "Position < 0.10 m and attitude < 0.20 rad"),
        ]
    ]
    fig.legend(
        handles=legend, loc="lower center", bbox_to_anchor=(0.56, 0.015), ncol=2, frameon=False
    )
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("release/summary.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    rows = list(calculate(a.input))
    chart({(r["policy"], r["mass"]): r for r in rows}, a.out / "comparison.png")
    with (a.out / "comparison.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
