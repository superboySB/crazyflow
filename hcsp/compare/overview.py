"""Validation curves, paired tests, attack placement and training mechanics."""

import json

import numpy as np

MAIN = ("ma", "mimic", "physical", "mappo")
LABELS = {
    "ma": "MA-BPTT",
    "mimic": "SuperMimic",
    "physical": "Physical BPTT",
    "mappo": "MAPPO",
    "long_ma": "MA-BPTT 2048",
    "long_mimic": "SuperMimic 2048",
    "cut": "No value gradient",
}
COLORS = {"ma": "#008383", "mimic": "#8B51B3", "physical": "#2271B2", "mappo": "#D25422"}
CASES = {"duel": "Standard", "gust": "Wind", "shift": "Wind + positions"}
INK = "#1a2e41"
PALE = "#46647a"


def read(path):
    return json.loads(path.read_text())


def path_for(source, method, seed):
    group = "extended" if method.startswith("long_") else "team"
    return source / group / method.removeprefix("long_") / str(seed)


def series(report, method, case, field, budget="full", split="fresh"):
    return np.array(
        [
            r[field]
            for r in report["rows"]
            if (r["method"], r["case"], r["budget"], r["split"]) == (method, case, budget, split)
        ]
    )


def stats(a):
    return dict(mean=float(np.mean(a)), sd=float(np.std(a, ddof=1)) if len(a) > 1 else None)


def summarize(report):
    aggregate = {}
    for split, budget in (
        ("fresh", "full"),
        ("fresh", "clock"),
        ("fresh", "real"),
        ("previous", "full"),
    ):
        methods = LABELS if budget == "full" else MAIN
        data = {}
        for case in CASES:
            values = {
                m: {k: series(report, m, case, k, budget, split) for k in ("reward", "win", "loss")}
                for m in methods
            }
            entry = {m: {k: stats(x) for k, x in fields.items()} for m, fields in values.items()}
            pairs = {}
            for left, right in (
                ("ma", "mimic"),
                ("ma", "physical"),
                ("ma", "mappo"),
                ("mimic", "physical"),
                ("mimic", "mappo"),
                ("physical", "mappo"),
                ("mimic", "cut"),
                ("long_ma", "long_mimic"),
            ):
                if left not in methods or right not in methods:
                    continue
                metrics = {}
                for k in ("reward", "win"):
                    delta = values[left][k] - values[right][k]
                    metrics[k] = dict(
                        **stats(delta), higher=int((delta > 0).sum()), lower=int((delta < 0).sum())
                    )
                pairs[f"{left}_minus_{right}"] = metrics
            data[case] = dict(results=entry, paired=pairs)
        aggregate[f"{split}_{budget}"] = data
    aggregate["seconds"] = {
        m: stats([v[m]["seconds"] for v in report["selection"]["seeds"].values()]) for m in LABELS
    }
    return aggregate


def finish(fig, path):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)
    print(path)


def style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#d6e2e7",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelcolor": PALE,
            "xtick.color": PALE,
            "ytick.color": PALE,
            "text.color": INK,
        }
    )


def grid(ax):
    ax.grid(axis="y", lw=0.8, color="#e0e9ed")
    ax.set_axisbelow(True)


def curves(source, report, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    seeds = list(report["selection"]["seeds"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6))
    fig.subplots_adjust(left=0.066, bottom=0.095, right=0.965, top=0.84, wspace=0.22, hspace=0.53)
    fig.text(0.066, 0.934, "3v3    /    Team learning", fontsize=20, weight="bold")
    sub = (
        f"{len(seeds)} paired training seeds   ·   {report['n']} held-out matches"
        " per seed and condition   ·   full Crazyflow evaluation"
    )
    fig.text(0.066, 0.892, sub, color=PALE, fontsize=11)
    marks = ["o", "s", "^", "D"]
    legend = []
    for ax in axes.ravel():
        grid(ax)
    for j, m in enumerate(MAIN):
        histories = [read(path_for(source, m, s) / "history.json") for s in seeds]
        cfg = read(path_for(source, m, seeds[0]) / "config.json")
        steps = np.array([v["step"] for v in histories[0]]) * cfg["batch"] / 1000
        reward = np.array([[v["reward"] for v in h] for h in histories])
        color = COLORS[m]
        legend.append(Line2D([0], [0], color=color, lw=2, marker=marks[j], label=LABELS[m]))
        axes[0, 0].plot(steps, reward.mean(0), color=color, lw=2, marker=marks[j], ms=4)
        axes[0, 0].fill_between(
            steps, reward.min(0), reward.max(0), linewidth=0, color=color, alpha=0.12
        )
        elapsed = np.array([[v["seconds"] for v in h] for h in histories])
        for t, r in zip(elapsed, reward):
            axes[0, 1].plot(t, r, color=color, lw=1.05, alpha=0.55, marker=marks[j], ms=2.5)
        for c, case in enumerate(CASES):
            values = series(report, m, case, "reward")
            x = c + (j - 1.5) * 0.20
            axes[1, 0].scatter(
                x + np.linspace(-0.055, 0.055, len(values)),
                values,
                color=color,
                marker=marks[j],
                s=22,
                edgecolor="white",
                linewidth=0.45,
                zorder=4,
            )
            axes[1, 0].hlines(values.mean(), x - 0.084, x + 0.084, color=color, lw=2.3, zorder=3)
        for k, budget in enumerate(("full", "real", "clock")):
            values = series(report, m, "shift", "win", budget) * 100
            x = k + (j - 1.5) * 0.21
            axes[1, 1].bar(x, values.mean(), color=color, alpha=0.94, width=0.19)
            axes[1, 1].text(
                x,
                values.mean() + 1.5,
                f"{values.mean():.1f}",
                ha="center",
                va="bottom",
                color=color,
                fontsize=8.5,
                weight="bold",
            )
    fig.legend(
        handles=legend,
        loc="upper right",
        bbox_to_anchor=(0.973, 0.975),
        ncol=4,
        frameon=False,
        fontsize=10.5,
        handlelength=1.7,
        columnspacing=1.5,
    )
    axes[0, 0].set_title("Validation   /   seed mean and range", loc="left")
    axes[0, 0].set_xlabel("Total training possessions (thousands)")
    axes[0, 1].set_title("Elapsed time   /   one line per seed", loc="left")
    axes[0, 1].set_xlabel("Seconds, including validation and JIT (log scale)")
    axes[0, 1].set_xscale("log")
    for ax in axes[0]:
        ax.set_ylabel("Validation score")
    axes[1, 0].set_title("Independent test   /   equal total samples", loc="left")
    axes[1, 0].set_xticks(range(3), CASES.values())
    axes[1, 0].set_xlim(-0.55, 2.55)
    axes[1, 0].set_ylabel("Team score")
    axes[1, 1].set_title("Wins   /   wind and varied positions", loc="left")
    axes[1, 1].set_xticks(range(3), ["Total samples", "Simulation cap", "Time cap"])
    axes[1, 1].set_ylim(0, 108)
    axes[1, 1].set_yticks(np.arange(0, 101, 20))
    axes[1, 1].set_ylabel("Blue win rate (%)")
    selection = report["selection"]
    fig.text(
        0.066,
        0.026,
        "Bottom left bars show seed means. Caps apply to completed validations. "
        f"Simulator cap {selection['simulator_cap']:,} possessions. "
        f"Time cap {selection['deadline']:.1f} seconds.",
        color=PALE,
    )
    finish(fig, out / "learning.png")


def decisions(source, report, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=True)
    fig.subplots_adjust(top=0.835, bottom=0.11, left=0.078, right=0.955, hspace=0.38, wspace=0.14)
    fig.text(0.078, 0.935, "Attack placement   /   held-out defense", fontsize=19, weight="bold")
    fig.text(
        0.078,
        0.891,
        "Each dot is a projected attack landing point after a physical hit. "
        "The opponent starts in a continuous range of positions.",
        color=PALE,
        fontsize=10.5,
    )
    colors = ["#c04e21", "#7e90a3", "#047f82"]
    legend = [
        Line2D([0], [0], color=c, lw=0, marker="o", markersize=7, label=label)
        for c, label in zip(colors, ("Blue loses", "Draw", "Blue wins"))
    ]
    fig.legend(
        handles=legend,
        ncol=3,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(0.958, 0.973),
        fontsize=11,
    )
    with np.load(source / "study" / "episodes.npz") as raw:
        for ax, m in zip(axes.ravel(), MAIN):
            rows = [
                i
                for i, r in enumerate(report["rows"])
                if r["method"] == m
                and (r["case"], r["split"], r["budget"]) == ("shift", "fresh", "full")
            ]
            use = raw["complete"][rows].astype(bool)
            x, y, w = [raw[k][rows][use] for k in ("defender_y", "landing_y", "net")]
            ax.set_facecolor("#fbfcfd")
            ax.axvline(0, lw=1, color="#d6e2e7")
            ax.axhline(0, lw=1, color="#d6e2e7")
            for state in (1, 0, -1):
                mask = w == state
                ax.scatter(x[mask], y[mask], s=5, color=colors[state + 1], alpha=0.32, lw=0)
            ax.set_xlim(-2, 2)
            ax.set_ylim(-3.6, 3.6)
            ax.axhline(-3, ls="--", color="#8ea1b3", lw=0.8)
            ax.axhline(3, ls="--", color="#8ea1b3", lw=0.8)
            ax.set_title(LABELS[m], loc="left", color=COLORS[m])
            ax.text(
                1,
                1.05,
                f"{len(w):,} attacks    ·    {np.mean(w == 1):.1%} won after attack",
                transform=ax.transAxes,
                ha="right",
                color=PALE,
                fontsize=9,
            )
    for ax in axes[:, 0]:
        ax.set_ylabel("Projected landing y (m)")
    for ax in axes[1]:
        ax.set_xlabel("Observed defender y (m)")
    fig.text(
        0.078,
        0.023,
        "Dashed lines mark the court edges. Only the first attack is shown. "
        "The match outcome can depend on later touches.",
        color=PALE,
    )
    finish(fig, out / "placement.png")


def controls(source, report, out):
    import matplotlib.pyplot as plt
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    seeds = list(report["selection"]["seeds"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), gridspec_kw={"width_ratios": [1, 1, 1.32]})
    fig.subplots_adjust(top=0.74, bottom=0.212, left=0.06, right=0.97, wspace=0.3)
    fig.text(0.06, 0.896, "Online fitting and ablations", fontsize=19, weight="bold")
    fig.text(
        0.06,
        0.825,
        "Left and center show SuperMimic training. "
        "Right shows the team score with wind and varied positions at equal sample budgets.",
        color=PALE,
    )
    for ax in axes:
        grid(ax)
    histories = [
        EventAccumulator(
            str(path_for(source, "mimic", s) / "tensorboard"), size_guidance={"scalars": 0}
        ).Reload()
        for s in seeds
    ]
    for ax, tag, title in zip(
        axes[:2], ("model_loss", "critic_loss"), ("Transition model", "Real return critic")
    ):
        t = np.array([item.step for item in histories[0].Scalars("train/" + tag)])
        y = np.array([[item.value for item in ev.Scalars("train/" + tag)] for ev in histories])
        ax.plot(t, np.maximum(1e-12, y.mean(0)), color=COLORS["mimic"], lw=2)
        ax.fill_between(t, y.min(0), y.max(0), color=COLORS["mimic"], alpha=0.16)
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Training batch")
    axes[0].set_ylabel("Objective (log scale)")
    axes[1].set_ylabel("Huber loss (log scale)")
    ax = axes[2]
    methods = ("ma", "long_ma", "mimic", "long_mimic", "cut", "frozen")
    model_match = read(source / "study" / "frozen.json")["rows"]
    for idx, m in enumerate(methods):
        if m == "frozen":
            values = np.array([r["reward"] for r in model_match if r["case"] == "shift"])
            color = "#746b3f"
        else:
            values = series(report, m, "shift", "reward")
            color = (
                COLORS["ma"] if m.endswith("ma") else COLORS["mimic"] if m != "cut" else "#768696"
            )
        ax.scatter(
            idx + np.linspace(-0.10, 0.10, len(values)),
            values,
            s=24,
            color=color,
            edgecolor="white",
            lw=0.6,
            zorder=4,
        )
        ax.hlines(values.mean(), idx - 0.22, idx + 0.22, color=color, lw=2.4, zorder=3)
    ax.set_xticks(range(6), ["MA", "MA +", "SM", "SM +", "SM cut", "Fixed V"])
    ax.set_title("Team score   /   paired seeds", loc="left")
    fig.text(
        0.06,
        0.055,
        "Shading spans seeds. + denotes four times as many updates. "
        "SM cut drops the value gradient. Fixed V reuses the frozen MA model.",
        color=PALE,
    )
    finish(fig, out / "ablation.png")


def run(args):
    if args.source is None:
        raise ValueError("Use --source outputs or --source release/bptt")
    report = read(args.source / "study" / "results.json")
    args.output.mkdir(parents=True, exist_ok=True)
    stats = summarize(report)
    (args.output / "summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    style()
    curves(args.source, report, args.output)
    decisions(args.source, report, args.output)
    controls(args.source, report, args.output)
