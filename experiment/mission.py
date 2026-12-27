"""Compact, auditable time series and a side-by-side comparison of the seed-3 missions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "original-1.0-s3": ("Upstream", "#3b5876"),
    "evaluate-1.0-s3": ("Fusion", "#bb5527"),
    "high-1.0-s3": ("Fusion + control", "#047969"),
}
FIELDS = (
    "t",
    "phase",
    "x",
    "y",
    "z",
    "xh",
    "yh",
    "zh",
    "vx",
    "vy",
    "vz",
    "sF",
    "sB",
    "valve",
    "energy",
)


def extract(root, out):
    for name in [*LABELS, "high-1.2-s9"]:
        d = json.loads((root / (name + ".json")).read_text())
        rows = d.pop("log")
        d["args"].pop("out", None)
        (out / (name + ".json")).write_text(json.dumps(d, indent=2) + "\n")
        with (out / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow({k: round(row[k], 7) if k != "phase" else row[k] for k in FIELDS})


def draw(root, out):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": "#1b3449",
            "axes.labelcolor": "#1b3449",
        }
    )
    fig, ax = plt.subplots(3, 1, figsize=(11.8, 6.7), sharex=True)
    fig.subplots_adjust(left=0.14, right=0.97, hspace=0.16, top=0.81, bottom=0.11)
    fig.text(0.045, 0.924, "From visual approach to valve rotation", fontsize=19, fontweight="bold")
    fig.text(
        0.045,
        0.873,
        "Industrial scene    /    RTX camera    /    Wind scale 1.0    /    Seed 3    /    Dots mark touchdown",
        color="#466174",
    )
    for name, (text, color) in LABELS.items():
        records = json.loads((root / (name + ".json")).read_text())
        arr = np.genfromtxt(root / (name + ".csv"), delimiter=",", names=True)
        t = arr["t"]
        error = 1000 * np.hypot(arr["x"] - arr["xh"], arr["y"] - arr["yh"])
        events = [stamp for stamp, phase in records["events"] if phase == "TOUCHDOWN"]
        ax[0].plot(t, arr["z"], color=color, lw=2, label=text)
        ax[0].scatter(
            events, np.interp(events, t, arr["z"]), s=52, color=color, edgecolor="white", zorder=8
        )
        ax[1].plot(t, error, color=color, lw=1.5)
        ax[2].plot(t, np.abs(arr["valve"]) / (2 * np.pi), color=color, lw=2)
        for idx in range(3):
            for stamp in events:
                ax[idx].axvline(stamp, alpha=0.16, color=color, lw=1)
    ax[0].legend(frameon=False, ncol=3, loc="upper right", fontsize=10)
    ax[1].set_yscale("log")
    ax[2].set_yticks([0, 1, 2])
    ax[2].set_xlim(0, 37)
    ax[2].set_xlabel("Simulation time (s)")
    for a, lab in zip(
        ax,
        ["Body height\n(m)", "Horizontal\nestimation\nerror (mm)", "Valve\n(turns)"],
        strict=True,
    ):
        a.set_ylabel(lab, rotation=0, ha="right", va="center", labelpad=24)
        a.spines[:].set_visible(False)
        a.tick_params(axis="both", colors="#546676", length=0, pad=6)
        a.grid(True, color="#dfe5e9")
    fig.savefig(out / "missions.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--out", type=Path, default=Path("outputs/curves"))
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        extract(args.root, args.out)
    draw(args.root if args.plot_only else args.out, args.out)
