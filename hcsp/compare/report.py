"""Visualize seed-level comparisons without pooling repeat evaluations as independent samples."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

LABELS = {"ma": "MA-BPTT", "mappo": "MAPPO", "wm": "MAPPO-WM"}
COLORS = {"ma": "#0a7a81", "mappo": "#c95d2f", "wm": "#6a58bd"}
CASES = {"duel": "Standard", "gust": "Strong wind", "shift": "Wind + positions"}
INK = "#14273b"


def read(path):
    return json.loads(path.read_text())


def aggregate(rows, budget, case, field, method):
    return {
        row["seed"]: row[field]
        for row in rows
        if (row["budget"], row["case"], row["method"]) == (budget, case, method)
    }


def summarize(values):
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return dict(mean=mean, sd=sd)


def statistics(report):
    rows = report["rows"]
    result = {}
    for budget in ("best", "timed"):
        cases = {}
        for case in CASES:
            fields = {}
            for metric in ("reward", "win", "loss", "complete"):
                values = {m: aggregate(rows, budget, case, metric, m) for m in LABELS}
                means = {m: summarize(list(x.values())) for m, x in values.items()}
                for m in ("mappo", "wm"):
                    delta = [val - values[m][i] for i, val in values["ma"].items()]
                    means["ma_minus_" + m] = dict(
                        **summarize(delta),
                        higher=int(sum(x > 0 for x in delta)),
                        lower=int(sum(x < 0 for x in delta)),
                    )
                fields[metric] = means
            cases[case] = fields
        result[budget] = cases
    result["seconds"] = {
        m: summarize([v[m]["seconds"] for v in report["selections"].values()]) for m in LABELS
    }
    return result


def plot_lines(axes, source, seeds):
    first = []
    for m in LABELS:
        color = COLORS[m]
        histories = [read(source / m / seed / "history.json") for seed in seeds]
        records = [[r for r in history if r["step"] > 0] for history in histories]
        first.extend(history[0]["reward"] for history in histories)
        step = np.array([r["step"] for r in records[0]])
        batch = read(source / m / seeds[0] / "config.json")["batch"]
        y = np.array([[r["reward"] for r in rec] for rec in records])
        x = step * batch / 1000
        lo, hi = np.min(y, 0), np.max(y, 0)
        axes[0].fill_between(x, lo, hi, alpha=0.13, color=color, linewidth=0)
        axes[0].plot(
            x,
            y.mean(0),
            lw=2.1,
            marker="o",
            ms=3,
            color=color,
            linestyle="--" if m == "wm" else "-",
        )
        for rec, series in zip(records, y):
            axes[1].plot(
                [r["seconds"] for r in rec],
                series,
                lw=1.2,
                color=color,
                alpha=0.65,
                marker="o",
                ms=2,
            )
    for ax in axes:
        ax.set_ylabel("Team score")
        ax.ticklabel_format(style="plain", useOffset=False, axis="y")
    axes[0].set_title("Validation   /   mean and seed range", loc="left")
    axes[1].set_title("Validation   /   one trace per seed", loc="left")
    axes[0].set_xlabel("Thousand possessions, including collection")
    axes[1].set_xlabel("Elapsed seconds, including validation (log scale)")
    axes[1].set_xscale("log")
    axes[1].yaxis.set_major_locator(plt.MaxNLocator(5))
    return np.mean(first)


def plot_test(ax, report, field):
    for idx, case in enumerate(CASES):
        for i, m in enumerate(LABELS):
            x = idx + (i - 1) * 0.23
            v = list(aggregate(report["rows"], "best", case, field, m).values())
            if field == "win":
                v = np.array(v) * 100
            offsets = np.linspace(-0.05, 0.05, len(v)) if len(v) > 1 else np.zeros(1)
            ax.scatter(
                x + offsets,
                v,
                s=27,
                color=COLORS[m],
                edgecolor="white",
                lw=0.7,
                alpha=0.85,
                zorder=3,
            )
            ax.hlines(np.mean(v), x - 0.08, x + 0.08, color=COLORS[m], lw=2.7, zorder=4)
    ax.set_xticks(range(3), CASES.values())
    ax.set_ylabel("Team score" if field == "reward" else "Blue wins (%)")
    ax.set_xlim(-0.5, 2.5)
    ax.ticklabel_format(style="plain", useOffset=False, axis="y")
    title = "First possession" if field == "reward" else "Full matches to first fault or 15 s"
    ax.set_title("Independent test   /   " + title, loc="left")


def draw(source, report, target):
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.titlepad": 11,
            "axes.edgecolor": "#ced9e0",
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": "#456076",
            "ytick.color": "#456076",
            "font.size": 10,
        }
    )
    seeds = list(report["selections"])
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=0.075, right=0.974, bottom=0.102, top=0.835, hspace=0.58, wspace=0.22)
    for ax in axes.ravel():
        ax.grid(axis="y", color="#e1e9ec", lw=0.8)
        ax.set_axisbelow(True)
    start = plot_lines(axes[0], source, seeds)
    plot_test(axes[1, 0], report, "reward")
    plot_test(axes[1, 1], report, "win")
    fig.text(0.075, 0.935, "3v3 volleyball   /   Crazyflow", fontsize=19, weight="bold")
    fig.text(
        0.075,
        0.89,
        f"{len(seeds)} paired seeds    ·    {report['n']} test matches per setting    ·    "
        f"Validation traces start after the first updates (initial mean {start:.3f}).",
        fontsize=11,
    )
    items = [
        Line2D([0], [0], color=COLORS[m], label=v, lw=3, linestyle="--" if m == "wm" else "-")
        for m, v in LABELS.items()
    ]
    fig.legend(
        handles=items,
        loc="upper right",
        frameon=False,
        ncol=3,
        bbox_to_anchor=(0.98, 0.981),
        fontsize=11,
    )
    fig.text(
        0.075,
        0.025,
        "Test dots show individual seed results at equal training budgets. Bars show means. "
        "Checkpoints maximize the validation team score.",
        fontsize=10,
        color="#456076",
    )
    fig.savefig(target, dpi=160)
    plt.close(fig)


def run(args):
    source = args.source or args.output
    args.output.mkdir(parents=True, exist_ok=True)
    report = read(source / "results.json")
    stats = statistics(report)
    (args.output / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    draw(source, report, args.output / "comparison.png")
    print("Training seconds", stats["seconds"])
    for phase in ("best", "timed"):
        for case in CASES:
            for field in ("reward", "win"):
                print(phase, case, field, stats[phase][case][field])
