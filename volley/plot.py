"""Recompute paired statistics and figures with no independent-game resampling."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from . import tables
from .evaluate import METHODS, folder
from .storage import read, write

NAMES = {"attack": "Set & spike", "juggle": "Partner rally", "duel": "1 vs 1"}
LABEL = {
    "large": "MAPPO  8,192",
    "small": "MAPPO  4,096",
    "ma": "MA-BPTT  8,192",
    "cut": "MA-BPTT  /  cut",
    "limited": "MAPPO  /  real cap",
    "initial": "Initial actor",
    "guide": "Guide only",
    "transfer": "Skill swap",
}
COLOR = {
    "large": "#087e86",
    "small": "#356ab6",
    "ma": "#d36734",
    "cut": "#b83560",
    "limited": "#89778a",
    "initial": "#72889f",
    "guide": "#b5a596",
    "transfer": "#9b6288",
}
FIELDS = {"attack": "target", "juggle": "high", "duel": "win"}
YLAB = {"attack": "Target hit (%)", "juggle": "Crossings above 4 m", "duel": "Wins vs scripts (%)"}
INK = "#172f47"
PALE = "#4f6a7f"


def stats(values):
    a = np.asarray(values)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else None)


def summarize(report):
    """Each sample for uncertainty is one trained seed on identical test conditions."""
    values = {}
    for row in report["rows"]:
        branch = values.setdefault(row["condition"], {}).setdefault(row["method"], {})
        branch[row["seed"]] = {
            k: v for k, v in row.items() if k not in ("method", "condition", "seed")
        }
    groups = {}
    for case, methods in values.items():
        data = {}
        for method, rows in methods.items():
            data[method] = {
                k: stats([r[k] for r in rows.values()]) for k in next(iter(rows.values()))
            }
        paired = {}
        for left, right in (
            ("opened", "original"),
            ("opened", "upper"),
            ("opened", "swap"),
            ("large", "small"),
            ("large", "ma"),
            ("ma", "limited"),
            ("ma", "cut"),
            ("large", "initial"),
            ("large", "guide"),
            ("large", "transfer"),
        ):
            if left not in methods or right not in methods:
                continue
            a, b = methods[left], methods[right]
            if set(a) != set(b):
                raise ValueError("Unpaired seeds")
            delta = {}
            for key in next(iter(a.values())):
                d = np.array([a[s][key] - b[s][key] for s in sorted(a)])
                delta[key] = dict(**stats(d), higher=int((d > 0).sum()), lower=int((d < 0).sum()))
            paired[f"{left}_minus_{right}"] = delta
        groups[case] = dict(methods=data, paired=paired)
    timings = {
        m: stats([v[m]["seconds"] for v in report["selection"].values()])
        for m in next(iter(report["selection"].values()))
    }
    predictions = {}
    if report["models"]:
        predictions = {
            k: stats([x[k] for x in report["models"].values()])
            for k in next(iter(report["models"].values()))
        }
    cut = {}
    if report.get("cut_models"):
        cut = {
            k: stats([x[k] for x in report["cut_models"].values()])
            for k in next(iter(report["cut_models"].values()))
        }
    return dict(scenarios=groups, seconds=timings, model_check=predictions, cut_check=cut)


def order(data):
    return sorted(data["agents"], key=lambda a: (a.split("-")[0], int(a.split("-")[1])))


def matrix(data):
    names = order(data)
    values = np.full((len(names), len(names)), np.nan)
    for row in data["pairs"]:
        a, b = names.index(row["a"]), names.index(row["b"])
        values[a, b] = row["win"]
        values[b, a] = row["loss"]
    return values


def cross_summary(data):
    subset = [r for r in data["pairs"] if r["a"].split("-")[0] != r["b"].split("-")[0]]
    wins = []
    losses = []
    for row in subset:
        is_large = row["a"].startswith("large")
        wins.append(row["win" if is_large else "loss"])
        losses.append(row["loss" if is_large else "win"])
    return dict(
        large=float(np.mean(wins)),
        small=float(np.mean(losses)),
        draw=float(1.0 - np.mean(wins) - np.mean(losses)),
        pairs=len(subset),
        games=len(subset) * data["n"],
    )


def style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlepad": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#c4d6e1",
            "xtick.color": PALE,
            "ytick.color": PALE,
            "axes.labelcolor": PALE,
            "savefig.facecolor": "white",
        }
    )


def headline(fig, title, subtitle, items=()):
    fig.text(0.057, 0.921, title, fontsize=20, weight="bold")
    fig.text(0.057, 0.871, subtitle, fontsize=11, color=PALE)
    if items:
        legend = [Line2D([0], [0], color=COLOR[m], lw=2.6, label=LABEL[m]) for m in items]
        fig.legend(
            handles=legend,
            ncol=2,
            frameon=False,
            loc="upper right",
            bbox_to_anchor=(0.974, 0.99),
            fontsize=10,
        )


def style_axes(axes):
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.85, color="#dfe9ef")


def save(fig, out, name):
    path = out / f"{name}.png"
    fig.savefig(path, dpi=157)
    plt.close(fig)
    print(path)


def training(source, reports, out):
    f, axes = plt.subplots(2, 3, figsize=(15.3, 7.7))
    f.subplots_adjust(top=0.761, left=0.059, right=0.969, bottom=0.125, hspace=0.55, wspace=0.29)
    style_axes(axes)
    headline(
        f,
        "VolleyBots   /   Training",
        "Validation means by sample count (top) and individual runs by wall time (bottom).",
        tuple(next(iter(reports["attack"]["selection"].values()))),
    )
    for j, task in enumerate(METHODS):
        meta = reports[task]["selection"]
        scale = 1 if task == "juggle" else 100
        for method, config in next(iter(meta.values())).items():
            trace = [read(folder(source, task, method, key) / "history.json") for key in meta]
            sample = np.array([v["step"] for v in trace[0]]) * config["batch"] / 1e6
            metric = np.array([[v[FIELDS[task]] for v in h] for h in trace]) * scale
            times = np.array([[v["seconds"] for v in h] for h in trace])
            color = COLOR[method]
            axes[0, j].fill_between(sample, metric.min(0), metric.max(0), color=color, alpha=0.14)
            axes[0, j].plot(sample, metric.mean(0), color=color, lw=2.1, marker="o", ms=3)
            for a, b in zip(times, metric):
                axes[1, j].plot(a, b, color=color, lw=1, alpha=0.62)
        axes[0, j].set_title(NAMES[task], loc="left")
        axes[0, j].set_xlabel("Episodes (millions)")
        axes[1, j].set_xscale("log")
        time_axis = axes[1, j].xaxis
        time_axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        time_axis.set_major_formatter(StrMethodFormatter("{x:g}"))
        time_axis.set_minor_formatter(NullFormatter())
        axes[1, j].set_xlabel("Seconds (log scale)")
        for ax in axes[:, j]:
            ax.set_ylim((-3.5, 104) if task != "juggle" else (-0.4, 14.6))
            ax.set_ylabel(YLAB[task])
    f.text(
        0.057,
        0.027,
        "Shading spans training seeds. Episode budgets include model"
        " acquisition and imagination. The cap uses the MA-BPTT simulator budget.",
        color=PALE,
    )
    save(f, out, "training")


def stress(reports, summary, out):
    f, axes = plt.subplots(2, 3, figsize=(15.3, 7.8), gridspec_kw={"height_ratios": [1.15, 0.85]})
    f.subplots_adjust(top=0.764, left=0.058, right=0.968, bottom=0.133, hspace=0.53, wspace=0.27)
    headline(
        f,
        "Robustness   /   Closed loop",
        "Full Crazyflow held-out episodes. Upper bands span training seeds."
        " Lower plots use standard conditions.",
        tuple(next(iter(reports["attack"]["selection"].values()))),
    )
    style_axes(axes)
    for j, task in enumerate(METHODS):
        field = FIELDS[task]
        scale = 1 if task == "juggle" else 100
        upper, lower = axes[:, j]
        data = summary[task]["scenarios"]
        upper.set_title(NAMES[task], loc="left")
        conditions = list(data)
        for method in next(iter(reports[task]["selection"].values())):
            traces = [
                [
                    row[field]
                    for row in reports[task]["rows"]
                    if row["method"] == method and row["condition"] == c
                ]
                for c in conditions
            ]
            x = np.arange(len(conditions))
            y = np.array(traces) * scale
            upper.fill_between(x, y.min(1), y.max(1), alpha=0.135, color=COLOR[method])
            upper.plot(x, y.mean(1), marker="o", ms=5, color=COLOR[method], lw=2.1)
        upper.set_xticks(np.arange(len(conditions)), [s.title() for s in conditions])
        lower.set_title("Control ablations", loc="left", fontsize=11)
        labels = []
        for k, m in enumerate(("initial", "guide", "transfer", "large")):
            if m not in data["nominal"]["methods"]:
                continue
            y = data["nominal"]["methods"][m][field]["mean"] * scale
            lower.bar(k, y, color=COLOR[m], width=0.68)
            lower.text(k, y + scale * 0.026, f"{y:.1f}", color=INK, ha="center", fontsize=10)
            labels.append(["Initial", "Guide", "Swap", "Full"][k])
        lower.set_xticks(np.arange(len(labels)), labels)
        for ax in axes[:, j]:
            ax.set_ylim((0.0, 112.0) if scale == 100 else (0.0, 15.5))
            ax.set_ylabel(YLAB[task])
    f.text(
        0.057,
        0.037,
        "Initial = untrained shot policy. Guide = no low-level PPO residual."
        " Swap = new low-level skill with the same shot policy. Full = MAPPO 8,192.",
        color=PALE,
    )
    save(f, out, "stress")


def scatter(source, report, out):
    methods = [
        m
        for m in ("large", "small", "ma", "cut", "limited")
        if m in next(iter(report["selection"].values()))
    ]
    f, axes = plt.subplots(2, len(methods), squeeze=False, figsize=(4.1 * len(methods) + 0.7, 8.8))
    f.subplots_adjust(top=0.787, left=0.072, right=0.98, bottom=0.11, wspace=0.17, hspace=0.31)
    headline(
        f,
        "Set & spike   /   Where did the ball land?",
        "Terminal ball centers at ground contact. Percentages include early"
        " faults and misses outside this view.",
    )
    with np.load(source / "test/attack.npz") as values:
        for col, m in enumerate(methods):
            for row, c in enumerate(("nominal", "gust")):
                ax = axes[row, col]
                rows = [
                    i
                    for i, r in enumerate(report["rows"])
                    if r["method"] == m and r["condition"] == c
                ]
                x = values["x"][rows].ravel() + 4.5
                y = values["y"][rows].ravel()
                valid = values["code"][rows].ravel() == 5
                in_ring = values["target"][rows].ravel().astype(bool)
                ax.axhline(0.0, color="#dce6eb", lw=1)
                ax.axvline(0.0, color="#dce6eb", lw=1)
                for mask, color in ((valid & ~in_ring, "#d55237"), (valid & in_ring, "#057e88")):
                    ax.scatter(x[mask], y[mask], s=2, alpha=0.23, c=color, lw=0)
                ax.add_patch(Circle((0.0, 0.0), 1.0, fill=False, edgecolor=INK, lw=1.2))
                ax.set_aspect("equal")
                ax.set(
                    xlim=(-2.2, 2.2),
                    ylim=(-2.2, 2.2),
                    xticks=(-2, -1, 0, 1, 2),
                    yticks=(-2, -1, 0, 1, 2),
                )
                if row == 0:
                    ax.set_title(LABEL[m], fontsize=12, loc="left", color=COLOR[m])
                if col == 0:
                    ax.set_ylabel(c.title() + "   /   y (m)", weight="bold")
                if row == 1:
                    ax.set_xlabel("x + 4.5 (m)")
                ax.text(
                    0.04,
                    0.93,
                    f"{in_ring.mean():.2%} hit",
                    transform=ax.transAxes,
                    color=INK,
                    weight="bold",
                )
    f.text(
        0.057,
        0.025,
        "The ring has radius 1 m. Turquoise points hit the target. Orange"
        " points reached the ground outside the target.",
        color=PALE,
    )
    save(f, out, "landing")


def tournament(report, out):
    matrix_data = matrix(report)
    names = order(report)
    labels = [name.replace("large-", "8k / ").replace("small-", "4k / ") for name in names]
    f, (ax, bar) = plt.subplots(1, 2, figsize=(14.1, 7.7), gridspec_kw={"width_ratios": [1.5, 1.0]})
    f.subplots_adjust(top=0.776, left=0.077, right=0.943, bottom=0.12, wspace=0.265)
    headline(
        f,
        "Head to head   /   Learned opponents",
        f"Row policy win rate (%). Each pair plays {report['n']:,} games."
        " Half of the serves go to each policy.",
    )
    ax.imshow(matrix_data, cmap="PuBuGn", vmin=0, vmax=1)
    n = len(names)
    ax.set_xticks(range(n), labels, rotation=32, ha="right", fontsize=9)
    ax.set_yticks(range(n), labels)
    for i, j in np.ndindex(matrix_data.shape):
        v = matrix_data[i, j]
        ax.text(
            j,
            i,
            "—" if np.isnan(v) else f"{v * 100:.1f}",
            ha="center",
            va="center",
            color="white" if v > 0.62 else INK,
            fontsize=9,
        )
    wins = np.nanmean(matrix_data, axis=1)
    losses = np.nanmean(matrix_data, axis=0)
    draws = 1.0 - wins - losses
    y = np.arange(n)
    bar.barh(y, wins, color=COLOR["large"], label="Win")
    bar.barh(y, draws, left=wins, color="#abc0ce", label="Draw")
    bar.barh(y, losses, left=wins + draws, color="#d87e5e", label="Loss")
    for pos, num in enumerate(wins):
        bar.text(
            0.022,
            pos,
            f"{num:.1%}",
            va="center",
            color="white" if num > 0.18 else INK,
            weight="bold",
        )
    bar.set(
        yticks=y,
        yticklabels=labels,
        xlim=(0.0, 1.0),
        xlabel="Fraction against all other learned opponents",
    )
    bar.invert_yaxis()
    bar.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3)
    f.text(
        0.057,
        0.026,
        "8k and 4k denote 8,192 and 4,096 environments per update. The"
        " number after / is the training seed. No script is used here.",
        color=PALE,
    )
    save(f, out, "cross")


def opening(source, report, out):
    names = ("original", "swap", "upper", "opened")
    labels = ("Original", "Skill only", "Actor only", "Both")
    colors = ["#8c9cab", "#b78367", "#4178ad", "#087e86"]
    f, axes = plt.subplots(2, 3, figsize=(15.2, 8.5))
    f.subplots_adjust(top=0.771, left=0.071, right=0.967, bottom=0.13, wspace=0.28, hspace=0.44)
    headline(
        f,
        "Partner rally   /   The first shot",
        "The opening policy and skill act only until first contact. Later shots use the"
        " same frozen MAPPO team in every group.",
    )
    style_axes(axes)
    for row, condition in enumerate(("nominal", "gust")):
        subset = [r for r in report["rows"] if r["condition"] == condition]
        dist = axes[row, 0]
        with np.load(source / "test/opening.npz") as a:
            h = a["first_height"]
        for col, name in enumerate(names):
            idx = [
                i
                for i, d in enumerate(report["rows"])
                if d["condition"] == condition and d["method"] == name
            ]
            heights = h[idx].ravel()
            x = np.linspace(2.75, 4.9, 95)
            cdf = np.searchsorted(np.sort(heights), x, side="right") * 100.0 / len(heights)
            dist.plot(x, cdf, lw=2, color=colors[col], label=labels[col])
        dist.axvline(4.0, color=INK, linestyle="--", lw=1.3)
        dist.set(
            xlim=(2.75, 4.9),
            ylim=(0, 105),
            ylabel="Cumulative episodes (%)",
            xlabel="First crossing height (m)",
        )
        if row == 0:
            handles, labels_ = dist.get_legend_handles_labels()
            f.legend(
                handles,
                labels_,
                ncol=2,
                loc="upper right",
                bbox_to_anchor=(0.975, 0.98),
                frameon=False,
                fontsize=10,
            )
        dist.set_title(condition.title() + "   /   First crossing", loc="left")
        for k, (metric, title) in enumerate(
            (("first", "First shot above 4 m"), ("strict", "All crossings above 4 m"))
        ):
            ax = axes[row, k + 1]
            for j, m in enumerate(names):
                all_scores = 100 * np.array([r[metric] for r in subset if r["method"] == m])
                y = all_scores.mean()
                ax.bar(j, y, color=colors[j], width=0.67)
                ax.vlines(j, all_scores.min(), all_scores.max(), color=INK, lw=1.5)
                ax.text(
                    j, all_scores.max() + 3.0, f"{y:.1f}", color=INK, ha="center", weight="bold"
                )
            ax.set_xticks(range(4), labels, fontsize=9)
            ax.set(ylim=(0, 115), ylabel="Episodes (%)")
            ax.set_title(title, loc="left")
    f.text(
        0.057,
        0.033,
        "The all-crossings metric also requires 16 s of play and at least "
        "10 passes. Dark lines span training seeds. Missing first crossings count as 0 m.",
        color=PALE,
    )
    save(f, out, "opening")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/plots"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    studies = {task: read(args.source / "test" / f"{task}.json") for task in METHODS}
    summary = {task: summarize(data) for task, data in studies.items()}
    cross = read(args.source / "test/cross.json")
    summary["cross"] = cross_summary(cross)
    style()
    extra = args.source / "test/opening.json"
    if extra.is_file():
        data = read(extra)
        meta = {
            k: {"opening": read(folder(args.source, "juggle", "opening", k) / "config.json")}
            for k in data["selection"]
        }
        summary["opening"] = summarize(dict(rows=data["rows"], selection=meta, models={}))
        opening(args.source, data, args.output)
    write(args.output / "summary.json", summary)
    (args.output / "tables.md").write_text(tables.result(args.source, studies, summary))
    training(args.source, studies, args.output)
    stress(studies, summary, args.output)
    scatter(args.source, studies["attack"], args.output)
    tournament(cross, args.output)


if __name__ == "__main__":
    main()
