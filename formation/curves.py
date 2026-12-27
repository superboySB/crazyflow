"""Publication figures from per-episode measurements, validation CSVs and timing records."""

import json

import matplotlib.pyplot as plt
import numpy as np

from . import report

NAMES = {
    "full": "MAPPO",
    "mabptt": "MA-BPTT",
    "wide": "MAPPO 8192",
    "ultra": "MAPPO 16384",
    "original": "Four terms",
    "selected": "Searched weights",
    "stencil": "Nine ranges",
    "potential": "Fixed score",
    "range-rule": "Fixed + ranges",
    "straight": "Straight",
}
COLORS = dict(
    zip(
        NAMES,
        (
            "#097C71",
            "#B54D32",
            "#3967A6",
            "#128BBD",
            "#9455A0",
            "#B97712",
            "#6559A7",
            "#4B768C",
            "#728397",
            "#A4ADB8",
        ),
    )
)
SUITES = ("columns", "throws", "mixed", "wind", "dense")
LABELS = ("Columns", "Throws", "Mixed", "Wind", "Dense + fast")
STYLE = {
    "axes.spines.left": False,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.spines.bottom": False,
    "axes.titlecolor": "#142F47",
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 13,
    "axes.labelcolor": "#2D475F",
    "xtick.color": "#435A6E",
    "ytick.color": "#435A6E",
    "grid.color": "#DEE7ED",
    "axes.axisbelow": True,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "font.size": 10,
}


def load(path):
    """Read one release JSON file."""
    return json.loads(path.read_text())


def series(data, name, suite, field="success"):
    """Extract one measurement per seed, expressing event counts as percentages."""

    def value(row):
        v = row["suites"][suite]
        if field in (
            "success",
            "buffered",
            "clean",
            "column",
            "ball",
            "formed",
            "stable",
            "forward",
            "pair",
            "crash",
        ):
            return 100 * v[field] / v["episodes"]
        return v[field]

    return np.array([value(r) for r in data[name]["rows"]])


def describe(x):
    """Compute a cross-seed mean and sample deviation where defined."""
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None)


def summary(data):
    """Aggregate performance, paired differences and charged training costs."""
    result = {}
    for name in NAMES:
        rows = data[name]["rows"]
        metrics = {}
        for suite in rows[0]["suites"]:
            metrics[suite] = {
                field: describe(series(data, name, suite, field))
                for field in (
                    "success",
                    "buffered",
                    "clean",
                    "column",
                    "ball",
                    "stable",
                    "slot_error",
                    "laplacian",
                    "motor_change",
                    "min_y",
                    "reward",
                )
            }
        entry = dict(metrics=metrics)
        if name in report.TRAINED:
            times = [row["timing"] for row in rows]
            entry["cost"] = {
                key: describe(np.array([t[key] for t in times]))
                for key in ("compile_s", "train_s", "validate_s", "effective_decisions")
            }
            entry["cost"]["total_s"] = describe(
                np.array(
                    [
                        t["train_s"] + t["validate_s"] + t.get("world", {}).get("total_s", 0.0)
                        for t in times
                    ]
                )
            )
        result[name] = entry
    paired = {}
    for a, b in (
        ("mabptt", "full"),
        ("wide", "full"),
        ("ultra", "full"),
        ("selected", "original"),
        ("original", "full"),
        ("stencil", "full"),
    ):
        paired[a + "_minus_" + b] = {}
        for suite in SUITES:
            delta = series(data, a, suite) - series(data, b, suite)
            paired[a + "_minus_" + b][suite] = dict(
                **describe(delta), positive=int((delta > 0).sum()), values=delta.tolist()
            )
    return dict(methods=result, paired=paired)


def compare(root, source, data):
    """Matched wall time uses validation only. Test outcomes are reported at fixed sample count."""
    methods = ("full", "mabptt")
    rows = []
    gaps = {}
    for i, seed in enumerate(report.SEEDS):
        candidates = {}
        for name in methods:
            time = data[name]["rows"][i]["timing"]
            if data[name]["rows"][i]["seed"] != seed:
                raise ValueError("Unpaired training seeds")
            overhead = time.get("world", {}).get("total_s", 0.0)
            history = report.table(root / name / str(seed) / "validation.csv")
            candidates[name] = [
                dict(
                    elapsed=overhead + h["train_s"] + h["validate_s"],
                    step=int(h["step"]),
                    success=h["success"],
                    score=h["score"],
                )
                for h in history
            ]
        cutoff = min(v[-1]["elapsed"] for v in candidates.values())
        at_time = {
            name: max((h for h in seq if h["elapsed"] <= cutoff), key=lambda x: x["score"])
            for name, seq in candidates.items()
        }
        rows.append(dict(seed=seed, limit=cutoff, **at_time))
    with (
        np.load(source / "full.npz", allow_pickle=False) as a,
        np.load(source / "mabptt.npz", allow_pickle=False) as b,
    ):
        for scene in report.SUITES:
            if scene == "open":
                continue
            gaps[scene] = []
            for seed in report.SEEDS:
                key = f"{seed}_{scene}_"
                first = a[key + "success"]
                second = b[key + "success"]
                if first.shape != second.shape:
                    raise ValueError("Unpaired test sets")
                gaps[scene].append(
                    dict(
                        seed=seed,
                        neither=int((~first & ~second).sum()),
                        full_only=int((first & ~second).sum()),
                        mabptt_only=int((~first & second).sum()),
                        both=int((first & second).sum()),
                    )
                )
    return dict(wall_validation=rows, paired_episodes=gaps)


def margins(args, source):
    """Success curves using unchanged release policies and progressively larger safety radii."""
    x = np.arange(15, 41) / 100
    fig, axes = plt.subplots(1, 3, figsize=(13.9, 4.2), constrained_layout=True)
    for method in (
        "full",
        "mabptt",
        "wide",
        "ultra",
        "original",
        "selected",
        "stencil",
        "potential",
    ):
        with np.load(source / f"{method}.npz", allow_pickle=False) as ep:
            for i, suite in enumerate(("mixed", "wind", "dense")):
                names = report.SEEDS if method in report.TRAINED else [0]
                y = []
                for seed in names:
                    key = f"{seed}_{suite}_"
                    clearance = np.minimum(ep[key + "column_min"], ep[key + "ball_min"])
                    safe = (clearance[:, None] >= x[None, :]) & ep[key + "success"][:, None]
                    y.append(safe.mean(0) * 100)
                axes[i].plot(
                    x * 100, np.mean(y, 0), lw=2, color=COLORS[method], label=NAMES[method]
                )
    for i, ax in enumerate(axes):
        ax.set_ylim(0, 103)
        ax.set_title(("Mixed", "Wind", "Dense + fast")[i] + "  /  success (%)")
        ax.set_xlabel("Required center distance to obstacles (cm)")
        ax.grid(axis="y")
        ax.axvline(22, ls="--", lw=1, color="#7994A8")
    axes[2].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    finish(fig, args.output, "margins")


def finish(fig, output, name):
    """Write a publication figure and release its plotting resources."""
    fig.savefig(output / f"{name}.png", dpi=165)
    plt.close(fig)


def matrix(ax, values, rows, columns, title, minimum):
    """Annotate a method-by-scenario heatmap with observed percentages."""
    ax.imshow(values, aspect="auto", cmap="Blues", vmin=minimum, vmax=100)
    ax.set_xticks(np.arange(len(columns)), columns)
    ax.set_yticks(np.arange(len(rows)), [NAMES[k] for k in rows])
    for lab, name in zip(ax.get_yticklabels(), rows):
        lab.set_color(COLORS[name])
        lab.set_fontweight("bold")
    ax.set_title(title)
    for (i, j), x in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{x:.1f}",
            va="center",
            ha="center",
            weight="bold",
            color="white" if x > minimum + 0.58 * (100 - minimum) else "#1C465F",
        )


def outcomes(args, data):
    """Compare task success and additional buffered flight requirements."""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.75), constrained_layout=True)
    for ax, field, title in zip(
        axes,
        ("success", "buffered"),
        ("Mission success  /  %", "With additional clearance and formation checks  /  %"),
    ):
        values = np.array([[series(data, name, k, field).mean() for k in SUITES] for name in NAMES])
        matrix(ax, values, list(NAMES), LABELS, title, 20)
    finish(fig, args.output, "outcomes")


def history(root, name, field):
    """Stack aligned physical validation ledgers in training-seed order."""
    return np.array(
        [
            [r[field] for r in report.table(root / name / str(seed) / "validation.csv")]
            for seed in report.SEEDS
        ]
    )


def learning(args, data):
    """Plot learning progress against frame count and charged wall time."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.55), constrained_layout=True)
    for name in report.TRAINED:
        color = COLORS[name]
        times = data[name]["rows"][0]["timing"]
        y = history(args.root, name, "success") * 100
        steps = history(args.root, name, "step")[0]
        frame = steps / steps[-1] * times["frames"] / 1e6
        elapsed = history(args.root, name, "train_s") + history(args.root, name, "validate_s")
        elapsed = elapsed + times.get("world", {}).get("total_s", 0.0)
        error = history(args.root, name, "slot_error") * 100
        for ax, x, values in (
            (axes[0], frame, y),
            (axes[1], elapsed.mean(0), y),
            (axes[2], frame, error),
        ):
            ax.plot(x, values.mean(0), color=color, lw=2, label=NAMES[name])
            ax.fill_between(x, values.min(0), values.max(0), color=color, alpha=0.075)
    for i, ax in enumerate(axes):
        ax.set_title(
            (
                "Physical validation  /  %",
                "Validation vs. elapsed time  /  %",
                "Mean slot error  /  cm",
            )[i]
        )
        ax.set_xlabel("Charged seconds" if i == 1 else "Task frames (millions)")
        ax.grid(axis="y")
    axes[0].set_ylim(0, 103)
    axes[0].legend(loc="lower right", frameon=False, ncols=2, fontsize=8)
    axes[1].set_ylim(0, 103)
    finish(fig, args.output, "training")


def parallel(args, data, bench):
    """Compare throughput and compiled memory with matched-budget holdouts."""
    fig, axes = plt.subplots(1, 3, figsize=(14.7, 4.05), constrained_layout=True)
    rows = bench["rows"]
    x = np.arange(len(rows))
    labels = [str(r["batch"]) for r in rows]
    for ax, samples, color, title in (
        (
            axes[0],
            [r["task_frames_per_sec"] / 1e6 for r in rows],
            COLORS["full"],
            "PPO   /   million task frames per second",
        ),
        (
            axes[1],
            [r["temporary_bytes"] / 2**30 for r in rows],
            COLORS["wide"],
            "Compiled temporary buffers   /   GiB",
        ),
    ):
        ax.bar(x, samples, width=0.7, color=color)
        for i, v in enumerate(samples):
            ax.text(i, v + max(samples) * 0.025, f"{v:.2f}", ha="center", fontsize=9)
        ax.set_xticks(x, labels, rotation=25)
        ax.set_ylim(0, 1.16 * max(samples))
        ax.set_title(title)
        ax.set_xlabel("Parallel environments")
    ax = axes[-1]
    for k, name in enumerate(("full", "wide", "ultra")):
        for group, suite in enumerate(("mixed", "wind", "dense")):
            y = series(data, name, suite)
            x = group + (k - 1) * 0.25
            ax.scatter(
                x + np.linspace(-0.052, 0.052, len(y)),
                y,
                label=NAMES[name] if group == 0 else None,
                color=COLORS[name],
                edgecolor="white",
                s=54,
                zorder=3,
            )
            ax.plot([x - 0.095, x + 0.095], [y.mean()] * 2, color=COLORS[name], lw=2)
    ax.set_xticks([0, 1, 2], ["Mixed", "Wind", "Dense + fast"])
    ax.set_title("Holdout success   /   paired seeds (%)")
    ax.set_xlabel("Equal task frames")
    ax.legend(
        loc="lower left", frameon=False, ncols=3, fontsize=8, handletextpad=0.1, columnspacing=0.5
    )
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.45 * (hi - lo), hi + 0.12 * (hi - lo))
    for ax in axes:
        ax.grid(axis="y")
    finish(fig, args.output, "parallel")


def learned(args, data, drift):
    """Contrast world model errors, collision disagreement and size transfer."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0), constrained_layout=True)
    x = np.array([1, 5, 10, 25, 90])
    for j, name in enumerate(("full", "mabptt")):
        color = COLORS[name]
        traces = [r for r in drift["rows"] if r["name"] == name]
        pos = np.array([[r[f"position_{i}"] for i in x] for r in traces]) * 100
        axes[0].plot(x * 0.2, pos.mean(0), "o-", color=color, label=NAMES[name], lw=2)
        axes[0].fill_between(x * 0.2, pos.min(0), pos.max(0), color=color, alpha=0.11)
        axes[1].bar(
            np.arange(len(traces)) + (j - 0.5) * 0.34,
            [100 * r["optimistic"] for r in traces],
            width=0.30,
            color=color,
            label=NAMES[name],
        )
        axes[1].bar(
            np.arange(len(traces)) + (j - 0.5) * 0.34,
            [-100 * r["pessimistic"] for r in traces],
            width=0.30,
            color=color,
            alpha=0.58,
        )
        for i, suite in enumerate(("wind", "square", "tetragon", "hexagon")):
            y = series(data, name, suite)
            axes[2].errorbar(
                i + (j - 0.5) * 0.19, y.mean(), yerr=y.std(ddof=1), color=color, fmt="o", capsize=3
            )
    axes[0].set_title("Open-loop position RMSE  /  cm")
    axes[0].set_xscale("log")
    axes[0].set_xticks(x * 0.2, ["0.2", "1", "2", "5", "18"])
    axes[0].minorticks_off()
    axes[0].set_xlabel("Time since reset (s)")
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="#547080", lw=0.8)
    axes[1].set_xticks(range(len(report.SEEDS)), report.SEEDS)
    axes[1].set_title("Collision disagreement   /   % of runs")
    axes[1].set_xlabel("Above zero: model missed an event")
    axes[2].set_title("Transfer   /   mission success (%)")
    axes[2].set_xticks(range(4), ["3", "4", "5", "7"])
    axes[2].set_xlabel("Vehicles with wind and perturbations")
    for ax in axes:
        ax.grid(axis="y")
    finish(fig, args.output, "world")


def weight_plot(args):
    """Show the sampled weight vectors and their individual validation scores."""
    folder = args.root / "search"
    rows = report.table(folder / "weights.csv")
    picked = load(folder / "selection.json")["index"]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(
        2, 1, figsize=(11.7, 5.0), height_ratios=[1.0, 1.35], constrained_layout=True
    )
    ax = axes[0]
    bottom = np.zeros_like(x, dtype=float)
    for key, c in zip(
        ("formation", "obstacle", "forward", "smooth"), ("#147C75", "#DE8761", "#527BA7", "#B3BED2")
    ):
        values = np.array([r[f"w_{key}"] for r in rows])
        ax.bar(x, values, bottom=bottom, color=c, label=key.title())
        bottom += values
    ax.set_title("Stage 1  /  four normalized reward weights")
    ax.legend(frameon=False, ncols=4, loc="lower right", bbox_to_anchor=(1, 1.0))
    ax.set_xticks([])
    ax = axes[1]
    y = np.array([r["score"] for r in rows])
    ax.bar(x, y, color=["#0B8075" if i == picked else "#8DA9C0" for i in x])
    ax.set_xticks(x)
    ax.set_xlabel("Candidate index")
    ax.set_title("Validation score  /  equal training allocation per candidate")
    ax.grid(axis="y")
    for i, v in enumerate(y):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(min(y.min(), 0.0), 1.14 * y.max())
    finish(fig, args.output, "weights")


def robustness(args, source):
    """Plot one-factor latency and physical disturbance sweeps."""
    from .stress import METHODS

    fig, axes = plt.subplots(1, 3, figsize=(14.7, 4.2), constrained_layout=True)
    labels = (
        (
            ("base", "lag20", "lag60", "lag100", "lag200"),
            [0, 20, 60, 100, 200],
            "Command delay (ms)",
        ),
        (("base", "twice", "triple"), [1.5, 3.0, 4.5], "Perturbation amplitude"),
        (("base", "faster", "fastest"), [7.5, 11.25, 15], "Upper ball speed (m/s)"),
    )
    for method in METHODS:
        measured = load(source / f"stress-{method}.json")
        for ax, (keys, x, label) in zip(axes, labels):
            y = (
                np.asarray(
                    [[seed["cases"][k]["success"] for k in keys] for seed in measured["rows"]]
                )
                * 100
                / measured["count"]
            )
            color = COLORS[method]
            ax.plot(x, y.mean(0), "o-", ms=5, color=color, lw=2, label=NAMES[method])
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.12)
            ax.set_xticks(x)
            ax.set_xlabel(label)
    for i, ax in enumerate(axes):
        ax.set_ylim(0, 104)
        ax.grid(axis="y")
        ax.set_title(
            ("Delayed avoidance", "Airframe, wind and reset", "Faster throws")[i]
            + "  /  success (%)"
        )
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    finish(fig, args.output, "stress")


def visibility(args, source):
    """Plot the lead time before first contact for each observation method."""
    from .visibility import FIELDS

    observed = load(source / "visibility.json")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), constrained_layout=True)
    colors = ("#b64331", "#d87b45", "#e6b15c", "#457fb0", "#007c6d")
    labels = ("Unseen", "< 200 ms", "200–380 ms", "400–580 ms", "≥ 600 ms")
    methods = ("Any of 9 ranges", "Estimated location", "Relative sensor")
    for ax, key in zip(axes, ("mixed", "dense")):
        values = np.array([observed["results"][key]["stats"][f] for f in FIELDS])
        pct = values * 100 / values.sum(-1, keepdims=True)
        bottom = np.zeros(len(pct))
        y = np.arange(len(pct))
        for i, z in enumerate(pct.T):
            ax.barh(y, z, left=bottom, color=colors[i], height=0.71, label=labels[i])
            for j, w in enumerate(z):
                if w > 6:
                    ax.text(
                        bottom[j] + w * 0.5,
                        j,
                        f"{w:.0f}%",
                        color="#ffffff" if i != 2 else "#463412",
                        ha="center",
                        va="center",
                        weight="bold",
                    )
            bottom += z
        total = values[0].sum()
        ax.set_title(f"{key.capitalize()}   /   {total:,} first column contacts")
        ax.set_yticks(y, methods)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xticks([])
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    finish(fig, args.output, "visibility")


def draw(args):
    """Regenerate the release figures and machine-readable comparison."""
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.data or args.root / "report"
    data = {name: load(source / f"{name}.json") for name in NAMES}
    summary_data = summary(data)
    summary_data.update(compare(args.root, source, data))
    (args.output / "summary.json").write_text(json.dumps(summary_data, indent=2) + "\n")
    with plt.rc_context(STYLE):
        visibility(args, source)
        robustness(args, source)
        margins(args, source)
        outcomes(args, data)
        learning(args, data)
        parallel(args, data, load(source / "throughput.json"))
        learned(args, data, load(source / "drift.json"))
        weight_plot(args)
