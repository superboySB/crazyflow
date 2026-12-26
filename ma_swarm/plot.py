"""Plot the full validation history and paired held-out trials."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .evaluate import METHODS, read, records

COLORS = ("#086191", "#cf4c25", "#24816e")
LABELS = ("MAPPO", "MA-BPTT", "MAPPO-WM")
PAPER = "#f4f7fb"
INK = "#13293d"


def plot(root, results, out):
    stats = read(results)
    rows = records(root)
    figure, ax = plt.subplots(2, 2, figsize=(14, 8.5), facecolor=PAPER)
    figure.subplots_adjust(left=0.07, right=0.967, bottom=0.105, top=0.81, hspace=0.55, wspace=0.24)
    a, b, c, d = ax.flat
    figure.text(
        0.056, 0.921, "Four Crazyflies   /   crossing paths", fontsize=23, color=INK, weight="bold"
    )
    figure.text(
        0.056,
        0.872,
        "Held-out flight in Crazyflow   •   500 Hz safety checks   •   one team score",
        fontsize=12,
        color="#466079",
    )
    legend = [Line2D([], [], color=col, lw=3, label=lab) for col, lab in zip(COLORS, LABELS)]
    figure.legend(
        handles=legend,
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(0.973, 0.969),
        fontsize=11,
        frameon=False,
        handlelength=1.35,
        columnspacing=1.2,
    )
    for axes, title in zip(
        ax.flat,
        [
            "A    Validation success by update",
            "B    Validation return by elapsed time",
            "C    All four arrived without a violation",
            "D    Paired test by training seed",
        ],
    ):
        axes.set_facecolor("white")
        for spine in axes.spines.values():
            spine.set_visible(False)
        axes.set_title(title, loc="left", pad=11, fontsize=13, color=INK, weight="bold")
        axes.tick_params(length=0, labelcolor="#40566a", pad=6)
        axes.set_axisbelow(True)
        axes.grid(axis="y", color="#dfe9f0")
    n = len(stats["seeds"])
    suites = ("jitter", "wind", "stress")
    indices = np.arange(n)
    group = np.arange(len(suites))
    paired = []
    for i, (method, col) in enumerate(zip(METHODS, COLORS)):
        data = rows[method]
        steps = np.asarray([x["step"] for x in data[::n]])
        elapsed = (
            np.asarray([x["elapsed_s"] for x in data[::n]])
            + read(root / method / "config.json")["model_s"]
        )
        for x, key, axes in [(steps, "success", a), (elapsed, "reward", b)]:
            y = np.asarray([row[key] for row in data]).reshape(-1, n)
            axes.fill_between(x, y.min(1), y.max(1), alpha=0.085, color=col, lw=0)
            axes.plot(x, y.mean(1), color=col, lw=2, marker="o", ms=3)
        test = stats["results"][method]
        per_suite = np.asarray(
            [[row[k]["success"] / stats["per_suite"] for k in suites] for row in test]
        )
        centers = group + (i - 1) * 0.24
        c.bar(centers, per_suite.mean(0), color=col, width=0.207)
        for x, y in zip(centers, per_suite.mean(0)):
            c.text(
                x,
                y + 0.018,
                f"{100 * y:.1f}",
                fontsize=8,
                ha="center",
                va="bottom",
                color=col,
                weight="bold",
            )
        rate = per_suite.mean(-1)
        paired.append(rate)
    for i, y in enumerate(paired):
        d.scatter(
            indices + (i - 1) * 0.13,
            y,
            color=COLORS[i],
            s=55,
            zorder=3,
            edgecolors="white",
            linewidths=0.5,
        )
    for i, ys in enumerate(np.asarray(paired).T):
        d.plot(i + np.array([-0.13, 0, 0.13]), ys, color="#96a7b8", lw=1.4)
    d.set_xticks(indices, stats["seeds"])
    d.set_xlim(-0.5, n - 0.5)
    c.set_xticks(group, ["Jitter", "Wind + jitter", "Stress"])
    c.set_ylim(0, 1.13)
    a.set_ylim(-0.03, 1.05)
    for axes in [a, c, d]:
        axes.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_xlabel("Policy update", color=INK)
    b.set_xlabel("Seconds, including world-model data and fit", color=INK)
    d.set_xlabel("Training seed", color=INK)
    figure.text(
        0.07,
        0.021,
        "Lines show means, bands show the seed range.    Test suites have equal weight.",
        fontsize=10,
        color="#415970",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=140)
    plt.close(figure)
    if "wm_trial" in stats and "time_trial" in stats:
        plot_extended(root, stats, out.with_name("extended.png"))


def plot_extended(root, stats, out):
    """Do not interpolate the result of the intermediate MAPPO comparison."""
    methods = ("mappo", "mabptt_time", "mappo_wm_long")
    fig, (time, test) = plt.subplots(1, 2, figsize=(14, 5.6), facecolor=PAPER)
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.2, top=0.75, wspace=0.24)
    fig.text(0.06, 0.896, "More updates in imagination", fontsize=22, color=INK, weight="bold")
    fig.text(
        0.06,
        0.822,
        "Crazyflow  •  800 MAPPO updates vs. extended runs on one frozen model",
        fontsize=12,
        color="#466079",
    )
    for ax in (time, test):
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelcolor="#40566a", pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe9f0")
    x = np.arange(len(stats["seeds"]))
    for i, (method, color, name) in enumerate(zip(methods, COLORS, LABELS, strict=True)):
        cfg = read(root / method / "config.json")
        data = read(root / method / "history.json")
        n = len(x)
        t = np.asarray([r["elapsed_s"] + cfg["model_s"] for r in data[::n]])
        v = np.asarray([r["reward"] for r in data]).reshape(-1, n)
        time.plot(t, v.mean(-1), ".-", lw=2, color=color, label=name)
        time.fill_between(t, v.min(1), v.max(1), color=color, alpha=0.08, lw=0)
        ys = [r["rate"] for r in stats["results"][method]]
        test.scatter(x + 0.18 * (i - 1), ys, s=60, color=color, lw=1, edgecolors="white")
        test.axhline(np.mean(ys), color=color, linestyle="--", lw=1.2)
    # Limit the vertical range to distinguish late changes near convergence.
    time.set_ylim(32.3, 34.3)
    time.set_xlabel("Elapsed seconds including model fit", color=INK)
    time.set_ylabel("Validation return   /   late training", color=INK)
    test.set_xticks(x, stats["seeds"])
    test.set_xlabel("Training seed", color=INK)
    test.set_ylabel("Held-out success", color=INK)
    test.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    fig.legend(loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 0.965), fontsize=11)
    fig.text(
        0.07,
        0.047,
        "Bands show the seed range.    Dashed lines show five-seed means.    "
        "The early, low-return phase is outside the left panel.",
        fontsize=10,
        color="#415970",
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/ma_swarm/release"))
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("outputs/ma/comparison.png"))
    args = parser.parse_args()
    plot(args.root, args.results or args.root / "scores.json", args.out)
