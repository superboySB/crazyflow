"""Plot registered validation curves and matched held-out sequences, keeping all seeds."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {
    "fit-2048": "2,048",
    "fit-8192": "8,192",
    "fit-16384": "16,384",
    "fit-32768-1024": "32,768",
    "fit-8192base": "8,192 clean",
    "fit-32768-8192": "32,768 long",
}
KEY, TEST_A, TEST_B, UNITS, TITLE = (
    "late_mm",
    "nominal_late",
    "augmented_late",
    "mm",
    "AVM-Twin    /    Horizontal error on the last six visual fixes",
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--summary", type=Path, default=Path("release/holdout.csv"))
    p.add_argument("--out", type=Path, default=Path("outputs/report"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with a.summary.open() as f:
        table = list(csv.DictReader(f))
    color = ["#09647b", "#23957f", "#d18a11", "#955da4", "#4275bb", "#cc4f46"]
    ink = "#132f44"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "text.color": ink,
            "font.size": 10,
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(13.8, 5.1), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.subplots_adjust(top=0.75, left=0.08, bottom=0.17, right=0.976, wspace=0.36)
    fig.text(0.046, 0.89, TITLE, fontsize=18, fontweight="bold")
    fig.text(
        0.046,
        0.825,
        "Three training seeds per setting   /   16,384 held-out sequences per condition   /   Lower is better",
        fontsize=11,
        color="#547187",
    )
    for axis in ax:
        axis.grid(visible=True, axis="both", color="#e7edf2", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, pad=5)
    summary = []
    for i, (key, label) in enumerate(LABELS.items()):
        matches = [r for r in table if r["name"].rsplit("-", 1)[0] == key]
        assert len(matches) == 3, key
        for r in matches:
            log = [
                json.loads(s)
                for s in (a.root / r["name"] / "scores.jsonl").read_text().splitlines()
            ]
            log = [row for row in log if row["tag"] == "valid"]
            x = np.array([row["step"] for row in log]) / int(r["updates"]) * 100
            y = np.array([row[KEY] for row in log])
            ax[0].plot(x, y, color=color[i], linewidth=1.2, alpha=0.64)
        vals = np.array([[float(r[k]) for k in [TEST_A, TEST_B]] for r in matches])
        mean, sd = vals.mean(0), vals.std(0, ddof=1)
        ax[1].plot(mean, [i, i], color="#b2c7d1", linewidth=2)
        for k, shape in enumerate(("o", "D")):
            ax[1].errorbar(
                mean[k],
                i,
                xerr=sd[k],
                fmt=shape,
                ecolor=color[i],
                capsize=3,
                color=color[i],
                mfc=color[i] if k else "white",
                mew=1.6,
                ms=7,
            )
        summary.append([key, label, *mean, *sd, np.mean([float(r["seconds"]) for r in matches])])
    ax[0].set(
        xlabel="Training budget used (%)",
        ylabel=f"Validation error ({UNITS})",
        xlim=(0, 100),
        yscale="linear",
    )
    ax[0].set_title("All checkpoints", loc="left", fontweight="bold", pad=12)
    ax[1].set(
        xlabel=f"Test error ({UNITS})",
        yticks=np.arange(len(LABELS)),
        yticklabels=list(LABELS.values()),
        ylim=(len(LABELS) - 0.5, -0.5),
    )
    for i, tick in enumerate(ax[1].get_yticklabels()):
        tick.set_color(color[i])
    ax[1].set_title("Selected checkpoints  ·  mean ± SD", loc="left", fontweight="bold", pad=12)
    fig.text(0.622, 0.035, "○  nominal       ◆  augmented", fontsize=10)
    fig.savefig(a.out / "learning.png", dpi=150)
    with (a.out / "groups.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["group", "label", "nominal", "augmented", "nominal_sd", "augmented_sd", "seconds"]
        )
        w.writerows(summary)


if __name__ == "__main__":
    main()
