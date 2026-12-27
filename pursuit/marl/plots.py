"""Create validation, cost, paired outcome and gradient figures from recorded results."""

import base64
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import report
from .extended import COLORS, LABELS, METHODS
from .paired import by_seed

STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "axes.labelcolor": "#344357",
    "axes.titlecolor": "#152C45",
    "xtick.color": "#405368",
    "ytick.color": "#405368",
    "axes.axisbelow": True,
    "grid.color": "#DEE5EB",
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "font.size": 10,
}


def training(args, cfg):
    fig, panels = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    entries = (
        ("team_steps", "val/safe", "Joint decisions (millions)", "Clean captures (%)"),
        ("total_s", "val/safe", "Seconds including model & validation", "Clean captures (%)"),
        ("team_steps", "val/first_s", "Joint decisions (millions)", "Time to capture (s)"),
    )
    for method, label, color in zip(METHODS, LABELS, COLORS):
        runs = [
            report.validation(args.root / method / str(seed) / "validation.csv")
            for seed in cfg["seeds"]
        ]
        for ax, (field, metric, xlabel, title) in zip(panels, entries):
            a = np.array([[r[field] for r in rows] for rows in runs]) / (
                1e6 if field == "team_steps" else 1
            )
            b = np.array([[r[metric] for r in rows] for rows in runs]) * (
                100 if metric.endswith("safe") else 1
            )
            for x, y in zip(a, b):
                ax.plot(x, y, color=color, alpha=0.12, lw=0.8)
            ax.plot(a.mean(0), b.mean(0), label=label, color=color, lw=2)
            ax.set_xlabel(xlabel)
            ax.set_title(title)
            ax.grid(axis="y")
    for ax in panels[:2]:
        ax.set_ylim(40, 100)
    panels[0].legend(loc="lower right", frameon=False, ncols=2, fontsize=9)
    fig.savefig(args.output / "training.png", dpi=155)
    plt.close(fig)


def outcomes(args, cfg, results):
    fig, axes = plt.subplots(
        1, 3, figsize=(14.5, 4.0), width_ratios=[1.1, 1.0, 1.34], constrained_layout=True
    )
    seeds = cfg["seeds"]
    x = np.arange(len(seeds))
    for m, (name, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
        v = by_seed(results, "full", name, "primary", "safe")
        axes[0].plot(x, v, color=color, alpha=0.33, lw=1)
        axes[0].scatter(x, v, color=color, s=42, label=label, zorder=5, edgecolor="white")
        for k, budget in enumerate(("half", "full", "all_steps", "clock")):
            q = by_seed(results, budget, name, "primary", "safe")
            axes[1].errorbar(
                k + (m - 1.5) * 0.15,
                q.mean(),
                yerr=q.std(ddof=1) if len(q) > 1 else 0,
                fmt="o",
                color=color,
                ms=5.5,
                elinewidth=1.2,
                capsize=2.5,
            )
    axes[0].set_xticks(x, [str(s) for s in seeds])
    axes[0].set_title("Clean captures  /  paired seeds")
    axes[0].set_xlabel("Training seed")
    axes[0].set_ylabel("Clean captures (%)")
    axes[1].set_title("Budget sensitivity  /  mean ± SD")
    axes[1].set_xticks(np.arange(4), ["Half", "Full", "All steps", "Clock"])
    axes[1].set_xlabel("Validation selection limit")
    low = min(a.get_ylim()[0] for a in axes[:2])
    high = max(a.get_ylim()[1] for a in axes[:2])
    for ax in axes[:2]:
        ax.grid(axis="y")
        ax.set_ylim(max(0, low - 1), min(100, high + 1))
    table = np.array(
        [
            [by_seed(results, "full", m, s, "safe").mean() for s in results["suites"]]
            for m in METHODS
        ]
    )
    axes[2].imshow(table, cmap="Blues", vmin=10, vmax=100, aspect="auto")
    axes[2].set_xticks(range(4), ["Stress", "Rotated", "Grid", "Mixed"])
    axes[2].set_yticks(range(4), LABELS)
    for tag, color in zip(axes[2].get_yticklabels(), COLORS):
        tag.set_color(color)
        tag.set_fontweight("bold")
    axes[2].set_title("Full budget  /  by scenario (%)")
    axes[2].set_xlabel("Mixed is an additional stress test")
    for (i, j), v in np.ndenumerate(table):
        axes[2].text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            weight="bold",
            color="white" if v >= 65 else "#153B5F",
        )
    fig.savefig(args.output / "outcomes.png", dpi=155)
    plt.close(fig)


def deadlines(args, results):
    """Probability of a clean capture by a given time, including all misses in the denominator."""
    with np.load(args.output / "episodes.npz") as table:
        first = table["first"]
        safe = table["safe"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.85), sharey=True, constrained_layout=True)
    clock = np.arange(801) / 100
    for i, (name, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
        idx = [
            j
            for j, r in enumerate(results["rows"])
            if r["method"] == name and "full" in r["budgets"]
        ]
        for k, ax in enumerate(axes):
            times = first[idx, k]
            selected = safe[idx, k]
            steps = np.bincount(times[selected].astype(int), minlength=len(clock))
            cumulative = 100 * np.cumsum(steps) / times.size
            ax.step(clock, cumulative, where="post", color=color, lw=2, label=label)
    for ax, title in zip(axes, ("Stress", "Rotated", "Grid", "Mixed")):
        ax.set_title(title)
        ax.grid(axis="y")
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel("Time since reset (s)")
    axes[0].set_ylabel("Clean captures by this time (%)")
    axes[-1].legend(loc="upper left", frameon=False, fontsize=9)
    fig.savefig(args.output / "deadlines.png", dpi=155)
    plt.close(fig)


def gradient_plot(args):
    summary = json.loads((args.output / "diagnostics.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.05), constrained_layout=True)
    x = np.array([1, 5, 10, 20, 80])
    for node, color in (("frozen", COLORS[3]), ("online", COLORS[2])):
        trajectory = (
            np.array([[summary[s][node][f"model/position_rmse_{t}"] for t in x] for s in summary])
            * 100
        )
        ax[0].plot(
            x * 0.1, trajectory.mean(0), "o-", lw=2, color=color, label=node.title() + " model"
        )
        ax[0].fill_between(x * 0.1, trajectory.min(0), trajectory.max(0), color=color, alpha=0.13)
    ax[0].set_title("Position drift  /  fixed commands")
    ax[0].set_xscale("log")
    ax[0].set_xticks(x * 0.1, ["0.1", "0.5", "1", "2", "8"])
    ax[0].minorticks_off()
    ax[0].set_xlabel("Prediction horizon (s)")
    ax[0].set_ylabel("Position RMSE (cm)")
    ax[0].legend(frameon=False)
    with np.load(args.output / "gradients.npz") as d:
        raw = d["values"]
        for k, h in enumerate(d["horizons"]):
            values = raw[:, k].reshape((raw.shape[0], 3, -1, 9)).astype(np.float64)
            for j, color in enumerate((COLORS[3], COLORS[2])):
                g, r = values[:, j + 1], values[:, 0]
                denominator = np.linalg.norm(g, axis=-1) * np.linalg.norm(r, axis=-1)
                good = denominator > 1e-12
                cos = np.clip((g * r).sum(-1)[good] / denominator[good], -1, 1)
                freq, bins = np.histogram(cos, bins=np.linspace(-1, 1, 26))
                panel = ax[k + 1]
                panel.stairs(100 * freq / len(cos), bins, color=color, lw=2)
                panel.stairs(100 * freq / len(cos), bins, color=color, fill=True, alpha=0.12)
                panel.axvline(np.median(cos), color=color, ls="--", lw=1.2)
            panel.axvline(0.0, color="#7D8EA7", lw=0.7)
            panel.set_title(f"First action  /  {h / 10:g} s gradient")
            panel.set_xlabel("Cosine vs. physical gradient")
            panel.set_ylabel("Windows per bin (%)")
    for panel in ax:
        panel.grid(axis="y")
    fig.savefig(args.output / "gradients.png", dpi=155)
    plt.close(fig)


def explorer(args, results):
    """Embed measurements compactly. The viewer needs no requests, scripts or service."""
    rows = []
    with np.load(args.output / "episodes.npz") as f:
        for i, row in enumerate(results["rows"]):
            values = (
                f["first"][i].astype("<u2")
                + (f["success"][i].astype("<u2") << 10)
                + (f["safe"][i].astype("<u2") << 11)
            )
            violations = np.rint(f["collision"][i] * 800).astype("<u2")
            payload = np.stack([values, violations], -1).astype("<u2").tobytes()
            rows.append(
                dict(
                    method=METHODS.index(row["method"]),
                    seed=row["seed"],
                    step=row["step"],
                    budgets=row["budgets"],
                    data=base64.b64encode(payload).decode(),
                )
            )
    data = dict(
        labels=LABELS,
        rows=rows,
        seeds=[int(x) for x in results["selections"]],
        count=results["count"],
        key=results["seed"],
    )
    template = Path(__file__).with_name("explorer.html").read_text()
    (args.output / "explorer.html").write_text(template.replace("/*RECORDS*/", json.dumps(data)))


def draw(args, cfg):
    results = json.loads((args.output / "results.json").read_text())
    with plt.rc_context(STYLE):
        training(args, cfg)
        outcomes(args, cfg, results)
        deadlines(args, results)
        gradient_plot(args)
        if (args.output / "value-results.json").exists():
            ablation(args, cfg, results)
    explorer(args, results)


def ablation(args, cfg, results):
    alternative = json.loads((args.output / "value-results.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.65), constrained_layout=True)
    for i, (key, label, color) in enumerate(
        (("mabptt", "MA-BPTT", COLORS[3]), ("mabptt-value", "MA-BPTT + value", "#6F578E"))
    ):
        runs = [
            report.validation(args.root / key / str(s) / "validation.csv") for s in cfg["seeds"]
        ]
        x = [r["step"] for r in runs[0]]
        y = np.array([[r["val/safe"] * 100 for r in rows] for rows in runs])
        for row in y:
            ax[0].plot(x, row, color=color, alpha=0.15, lw=0.75)
        ax[0].plot(x, y.mean(0), color=color, label=label, lw=2)
        if i == 0:
            test = by_seed(results, "full", key, "primary", "safe")
        else:
            test = np.array(
                [r["primary"]["safe"] * 100 / r["primary"]["episodes"] for r in alternative["rows"]]
            )
        idx = np.arange(len(test))
        ax[1].scatter(idx + (i - 0.5) * 0.34, test, color=color, s=65, label=label, zorder=3)
        if i == 0:
            baseline = test
        else:
            for k in idx:
                ax[1].plot(
                    [k - 0.17, k + 0.17], [baseline[k], test[k]], color="#8E9CAB", zorder=1, lw=1.4
                )
    ax[0].set_title("Frozen model  /  validation")
    ax[0].set_ylim(40, 100)
    ax[0].set_xlabel("Policy updates")
    ax[0].legend(loc="lower right", frameon=False)
    ax[1].set_xticks(np.arange(len(cfg["seeds"])), [str(s) for s in cfg["seeds"]])
    ax[1].set_xlabel("Training seed")
    ax[1].set_title("Holdout  /  paired seeds")
    for panel in ax:
        panel.grid(axis="y")
        panel.set_ylabel("Clean captures (%)")
    fig.savefig(args.output / "value.png", dpi=155)
    plt.close(fig)
