"""Figures from the actual 500 Hz trials, timing logs and action derivatives."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from . import arena, evaluate, trials

INK = "#142D42"
SUB = "#48647A"
BG = "#F2F6F8"
GRID = "#E1E9ED"
COLORS = ("#176CA0", "#7151AC", "#BE531C", "#007D6C", "#AA3763", "#88622C")
NAMES = (*arena.LABELS, "Frozen SM", "Truncated")
LABEL = dict(zip(trials.BASE, NAMES, strict=True))
COLOR = dict(zip(trials.BASE, COLORS, strict=True))


def page(title, subtitle, width=14, height=6):
    fig = plt.figure(figsize=(width, height), facecolor=BG)
    fig.text(0.05, 0.90, title, color=INK, fontsize=21, fontweight="bold")
    fig.text(0.05, 0.835, subtitle, color=SUB, fontsize=11)
    return fig


def panel(fig, box, title, horizontal=False):
    ax = fig.add_axes(box)
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=11)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, colors=SUB, pad=6, labelsize=9.5)
    ax.grid(axis="x" if horizontal else "y", color=GRID)
    ax.set_axisbelow(True)
    return ax


def save(fig, text, path):
    fig.text(0.05, 0.039, text, color=SUB, fontsize=10)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def legend(fig, methods):
    for i, m in enumerate(methods):
        fig.text(
            0.057 + i * 0.151, 0.755, "●  " + LABEL[m], fontsize=11, color=COLOR[m], weight="bold"
        )


def learning(root, stats, out):
    fig = page(
        "How much training does a safe crossing take?",
        "Primary study  /  each point is a scheduled validation in Crazyflow  /  higher is better",
        height=6.8,
    )
    legend(fig, trials.BASE)
    a = panel(fig, [0.073, 0.189, 0.41, 0.47], "A    Success by training round")
    b = panel(fig, [0.56, 0.189, 0.4, 0.47], "B    Return by elapsed time")
    n = len(stats["seeds"])
    for m in trials.BASE:
        hist = evaluate.read(root / m / "history.json")
        cfg = evaluate.read(root / m / "config.json")
        step = np.array([r["step"] for r in hist[::n]])
        sec = np.array([r["elapsed_s"] + cfg["model_s"] for r in hist[::n]])
        for ax, x, key in [(a, step, "success"), (b, sec, "reward")]:
            y = np.asarray([r[key] for r in hist]).reshape(-1, n)
            ax.fill_between(x, y.min(1), y.max(1), color=COLOR[m], alpha=0.055, lw=0)
            ax.plot(x, y.mean(1), color=COLOR[m], lw=1.9, marker=".", ms=5)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.set_xlabel("Round   /   128 episodes per seed", color=SUB)
    b.set_xscale("log")
    b.set_xlabel("Wall time in seconds, including model fitting (log scale)", color=SUB)
    save(
        fig,
        "Lines show means across training seeds. Shaded bands span the seed range. "
        "The first 32 online SuperMimic rounds fit the model and critic only.",
        out / "training.png",
    )


def paired(stats, out):
    fig = page(
        "Same flights, different training budgets",
        "Closed-loop test  /  each marker is a training seed  /  vertical bars show means",
        height=7.3,
    )
    groups = stats["results"]
    metrics = [
        ("full", "A    Full schedule"),
        ("samples", "B    Total step limit"),
        ("wall", "C    MAPPO time limit"),
    ]
    n = len(stats["seeds"])
    for col, (kind, title) in enumerate(metrics):
        axes = panel(fig, [0.125 + 0.282 * col, 0.158, 0.225, 0.56], title, horizontal=True)
        view = groups[kind]
        mset = list(trials.BASE)
        for i, m in enumerate(mset):
            if m not in view:
                continue
            row = view[m]
            y = len(mset) - i - 1
            points = np.asarray(row["rates"])
            axes.scatter(
                points, y + np.linspace(-0.18, 0.18, n), s=22, color=COLOR[m], alpha=0.83, zorder=4
            )
            axes.plot([row["mean"]] * 2, [y - 0.285, y + 0.285], lw=2.4, color=INK, zorder=3)
            axes.text(
                1.024,
                y,
                f"{100 * row['mean']:.2f}",
                ha="left",
                va="center",
                color=COLOR[m],
                fontsize=10,
                weight="bold",
                transform=axes.get_yaxis_transform(),
            )
        axes.set_yticks(range(len(mset)), [LABEL[m] for m in mset[::-1]] if col == 0 else [])
        axes.set_ylim(-0.55, len(mset) - 0.45)
        low = min(
            float(np.min(groups[k][m]["rates"]))
            for k, _ in metrics
            for m in trials.BASE
            if m in groups[k]
        )
        axes.set_xlim(max(-0.025, low - 0.025), 1.01)
        axes.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes.set_xlabel("Team success", color=SUB)
    save(
        fig,
        "Values at right are mean percentages. Each team must finish within nine seconds "
        "without a single safety violation. Extra 32k runs are shown separately.",
        out / "budgets.png",
    )


def wind(stats, out):
    fig = page(
        "What happens when the wind increases?",
        "Stress layout  /  the same initial states, goals and pillar positions at every wind level",
        height=6.7,
    )
    legend(fig, trials.BASE)
    sets = [
        (trials.BASE, "A    Primary training budget"),
        (arena.EXTENDED, "B    Extended frozen-model study"),
    ]
    for col, (methods, title) in enumerate(sets):
        ax = panel(fig, [0.073 + 0.48 * col, 0.187, 0.4, 0.465], title)
        x = np.asarray(stats["sweep"])
        ax.axvspan(0, 0.22, color="#DDE9EB", alpha=0.6, lw=0)
        if not all(m in stats["sweep_counts"] for m in methods):
            ax.text(0.5, 0.5, "No extended runs supplied", transform=ax.transAxes, ha="center")
        for i, m in enumerate(methods):
            if m not in stats["sweep_counts"]:
                continue
            short = m.removeprefix("long_")
            y = np.asarray(stats["sweep_counts"][m]) / stats["n"]
            c = COLOR[short]
            ax.plot(x, y.mean(1), lw=2.1, color=c, marker=["o", "s", "^", "v", "D", "X"][i], ms=5)
            ax.fill_between(x, y.min(1), y.max(1), alpha=0.055, lw=0, color=c)
        ax.set_xticks(x)
        ax.set_ylim(-0.015, 1.035)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Wind acceleration limit per axis (m/s²)", color=SUB)
    save(
        fig,
        "Success across paired scenes. Bands span the training seeds. "
        "The shaded strip marks the training wind range. Layout jitter is fixed at ±0.25 m.",
        out / "wind.png",
    )


def alignment(report, out):
    fig = page(
        "Do the action gradients point the same way?",
        "Cosine similarity against 4,500-step physics  /  same actor and scene within each panel",
        height=6.7,
    )
    setup = [
        (
            "sm_frozen",
            "A    Frozen-model actor, actions 1–45",
            [("full", "Full horizon"), ("terminal", "Short + value"), ("cut", "Short only")],
        ),
        (
            "supermimic",
            "B    Online actor, actions 1–10",
            [("terminal", "Short + value"), ("cut", "Short only")],
        ),
    ]
    for col, (method, title, keys) in enumerate(setup):
        figrows = [row for row in report["rows"] if row["actor"] == method]
        ax = panel(fig, [0.12 + 0.47 * col, 0.19, 0.34, 0.52], title, horizontal=True)
        ax.axvline(0, color="#8A9CA9", lw=1)
        for j, (key, _) in enumerate(keys):
            color = {"full": COLOR["mabptt"], "terminal": COLOR[method], "cut": COLOR["truncated"]}[
                key
            ]
            y = len(keys) - 1 - j
            arr = np.asarray([row["comparison"][key]["cosines"] for row in figrows])
            for seed, values in enumerate(arr):
                y0 = y + (seed - (len(arr) - 1) / 2) * 0.13
                ax.scatter(values, np.full(len(values), y0), color=color, s=11, alpha=0.16, lw=0)
                ax.scatter(
                    values.mean(), y0, marker="D", s=36, color=color, edgecolor="white", lw=0.7
                )
            ax.text(
                1.03,
                y,
                f"{arr.mean():.3f}",
                transform=ax.get_yaxis_transform(),
                color=color,
                fontsize=11,
                weight="bold",
                va="center",
            )
        ax.set_yticks(range(len(keys)), [x[1] for x in keys[::-1]])
        ax.set_xlim(-1.035, 1.035)
        ax.set_ylim(-0.58, len(keys) - 0.42)
        ax.set_xlabel("Opposite      ←      0      →      aligned", color=SUB)
    save(
        fig,
        "Dots show scenes. Diamonds show seed means. Labels show overall means. "
        "The physical reference always includes rewards through the final step.",
        out / "alignment.png",
    )


def phase_plot(root, stats, out, long=False):
    methods = (*arena.CONTROLS, *arena.PHASED)
    if long:
        methods = tuple("long_" + m for m in methods)
    if any(m not in stats["results"]["full"] for m in methods):
        return
    fig = page(
        "Do window effects persist in long runs?"
        if long
        else "Do the same windows work for every seed?",
        "Frozen model  /  same training seeds and initial policies  /  10-step windows",
        width=14,
        height=8.8,
    )
    n = len(stats["seeds"])
    for i, seed in enumerate(stats["seeds"]):
        fig.text(
            0.067 + i * 0.157, 0.772, f"●  Seed {seed}", weight="bold", color=COLORS[i], fontsize=11
        )
    captions = (
        "A    Fixed windows with value",
        "B    Fixed windows without value",
        "C    Random offsets with value",
        "D    Random offsets without value",
    )
    for k, (name, title) in enumerate(zip(methods, captions, strict=True)):
        top = k < 2
        left = 0.073 + 0.47 * (k % 2)
        ax = panel(fig, [left, 0.485 if top else 0.135, 0.393, 0.21], title)
        h = evaluate.read(root / name / "history.json")
        x = np.array([r["step"] for r in h[::n]])
        y = np.array([r["success"] for r in h]).reshape(-1, n)
        end = x[-1]
        ax.axvspan(end * 1.045, end * 1.26, lw=0, color="#DFEAEF")
        for i, rate in enumerate(stats["results"]["full"][name]["rates"]):
            c = COLORS[i]
            ax.plot(x, y[:, i], color=c, lw=1.5, alpha=0.81, marker=".", ms=4)
            ax.scatter(
                end * (1.08 + i * 0.036),
                rate,
                marker="D",
                color=c,
                s=29,
                edgecolor="white",
                lw=0.55,
                zorder=5,
            )
        ax.set_ylim(-0.065, 1.072)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        tx = np.linspace(0, end, 5)
        ax.set_xticks([*tx, 1.151 * end], [*[str(int(x)) for x in tx], "Test"])
        ax.set_xlim(-0.025 * end, 1.26 * end)
        if not top:
            ax.set_xlabel("Training round", color=SUB)
    save(
        fig,
        "Lines show validation success. Diamonds show held-out success for each seed’s best "
        "validation policy. Offset changes also affect the number of cuts.",
        out / ("phase-long.png" if long else "phase.png"),
    )


def extended(root, stats, out):
    if any(m not in stats["results"]["full"] for m in arena.EXTENDED):
        return
    fig = page(
        "When does additional training help?",
        "Frozen models  /  independent runs with longer learning-rate and exploration schedules",
        height=6.8,
    )
    legend(fig, arena.FROZEN)
    a = panel(fig, [0.074, 0.18, 0.411, 0.471], "A    Validation success")
    b = panel(fig, [0.556, 0.18, 0.401, 0.471], "B    Validation return")
    n = len(stats["seeds"])
    for m in arena.EXTENDED:
        h = evaluate.read(root / m / "history.json")
        x = np.array([r["step"] for r in h[::n]])
        for ax, key in [(a, "success"), (b, "reward")]:
            c = COLOR[m.removeprefix("long_")]
            y = np.array([r[key] for r in h]).reshape(-1, n)
            ax.plot(x, y.mean(1), color=c, lw=2, marker=".", ms=6)
            ax.fill_between(x, y.min(1), y.max(1), color=c, alpha=0.095, lw=0)
    for ax in (a, b):
        ax.set_xscale("symlog", linthresh=800)
        if x[-1] >= 32000:
            ax.set_xticks(
                [0, 400, 800, 2000, 4000, 8000, 16000, 32000],
                ["0", "400", "800", "2k", "4k", "8k", "16k", "32k"],
            )
        ax.set_xlabel("Training round   /   log scale after round 800", color=SUB)
    a.set_ylim(-0.025, 1.045)
    a.yaxis.set_major_formatter(PercentFormatter(1))
    save(
        fig,
        "All policies are validated in Crazyflow. Lines show seed means and bands span all seeds. "
        "The final point can differ from the policy selected for testing.",
        out / "extended.png",
    )


def sensitivity(report, out):
    fig = page(
        "How local is the gradient check?",
        "Directional derivatives  /  cosine similarity to reverse-mode AD ",
        height=6.7,
    )
    steps = report["steps"]
    for i, kind in enumerate(("first", "all")):
        a = panel(
            fig,
            [0.077 + i * 0.47, 0.194, 0.392, 0.50],
            ["A    Perturb only the first action", "B    Perturb all 45 actions together"][i],
        )
        for method in ("sm_frozen", "supermimic"):
            rows = [r for r in report["rows"] if r["direction"] == kind and r["actor"] == method]
            y = np.array([[p["cosine"] for p in r["finite"]] for r in rows])
            a.plot(
                steps, y.mean(0), color=COLOR[method], lw=2, marker="o", ms=5, label=LABEL[method]
            )
            a.fill_between(steps, y.min(0), y.max(0), color=COLOR[method], alpha=0.12, lw=0)
        a.set_ylim(-1.03, 1.07)
        a.set_xscale("log")
        a.set_xticks(steps, [f"{q:g}" for q in steps])
        a.set_xlabel("Central difference step along a unit direction", color=SUB)
        a.axhline(0, color="#93A0B0", lw=0.8)
        a.legend(frameon=False, loc="lower right")
    save(
        fig,
        "Lines are means across seeds. Bands span the seed range. Perturbations act on policy "
        "outputs before filtering and saturation.",
        out / "sensitivity.png",
    )


def stress(report, out):
    fig = page(
        "Which teams miss a goal in strong wind?",
        "Closed-loop flights  /  same stress layouts at every wind strength  /  disjoint outcomes",
        height=7.4,
    )
    outcomes = ("success", "missed_only", "unsafe_only", "both")
    labels = ("Safe arrival", "Missed goal only", "Violation only", "Both failures")
    colors = ("#007D6C", "#D8963B", "#BF536A", "#6E447D")
    for i, title in enumerate(labels):
        fig.text(
            0.059 + i * 0.215, 0.76, "■  " + title, color=colors[i], weight="bold", fontsize=11
        )
    names = {**LABEL, "phase_value": "Offset + V", "phase_cut": "Offset, no V"}
    for col, level in enumerate([0.5, 1.25, 1.5]):
        ax = panel(
            fig,
            [0.154 + 0.273 * col, 0.154, 0.239, 0.53],
            f"{level:.2f} m/s² per axis",
            horizontal=True,
        )
        i = report["sweep"].index(level)
        groups = report["counts"]
        methods = [m for m in (*arena.METHODS, *arena.EXTENDED, *arena.LONG_PHASED) if m in groups]
        left = np.zeros(len(methods))
        y = np.arange(len(methods))[::-1]
        for key, c in zip(outcomes, colors, strict=True):
            values = np.array([np.mean(groups[m][i][key]) / report["n"] for m in methods])
            ax.barh(y, values, left=left, height=0.64, color=c, lw=0)
            left += values
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_yticks(
            y,
            [
                (names[m.removeprefix("long_")] + " 32k" if m.startswith("long_") else names[m])
                for m in methods
            ]
            if col == 0
            else [],
        )
        if len(methods) > 4:
            ax.axhline(len(methods) - 4.5, color=GRID, lw=1)
    save(
        fig,
        "Each bar covers all seeds. A team can reach every goal after an earlier violation. "
        "A missed goal means at least one drone is outside its target at 9 s.",
        out / "failures.png",
    )


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path, default=trials.ROOT)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--out", type=Path, default=trials.OUT / "charts")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    results = args.results or args.release
    stats = evaluate.read(results / "scores.json")
    learning(args.release, stats, args.out)
    paired(stats, args.out)
    wind(stats, args.out)
    alignment(evaluate.read(results / "gradients.json"), args.out)
    phase_plot(args.release, stats, args.out)
    phase_plot(args.release, stats, args.out, long=True)
    extended(args.release, stats, args.out)

    for filename, plot in [("sensitivity.json", sensitivity), ("robustness.json", stress)]:
        if (results / filename).is_file():
            plot(evaluate.read(results / filename), args.out)
