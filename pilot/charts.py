"""Reduce raw flight results. Equal weights for tasks, disturbance levels, then seeds."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from . import task

INK = "#183447"
MILD = "#536E80"
COLORS = [
    "#08766D",
    "#D05E26",
    "#5268AC",
    "#A24169",
    "#756040",
    "#467B92",
    "#754BB1",
    "#658437",
    "#1F5265",
    "#AC4A3C",
]
KEYS = ("error", "rms", "peak", "p95_flight", "reward", "smooth", "success", "fraction")


def write(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def architecture(path):
    fig = plt.figure(figsize=(13.6, 5.7))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 13.6), ylim=(0, 5.7))
    ax.axis("off")

    def label(x, y, text, px, color=INK, bold=False):
        ax.text(
            x, y, text, fontsize=px, color=color, va="center", weight="bold" if bold else "normal"
        )

    def box(x, y, w, title, desc, primary=False):
        bg, fg, muted = ("#006D69", "white", "#e4f5f5") if primary else ("#EAF2F6", INK, MILD)
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, 1.25, boxstyle="round,pad=0.03,rounding_size=.12", fc=bg, ec="none"
            )
        )
        label(x + 0.16, y + 0.94, title, 12, fg, True)
        label(x + 0.16, y + 0.44, desc, 10, muted)

    def arrow(x, y, a, b):
        ax.add_patch(
            FancyArrowPatch((x, y), (a, b), arrowstyle="-|>", color=MILD, mutation_scale=13, lw=1.7)
        )

    label(0.26, 5.18, f"Crazyflow   /   {task.TITLE}", 20, INK, True)
    label(9.36, 5.18, f"{500 // task.TICKS} Hz policy    •    500 Hz physics", 12, COLORS[0], True)
    box(
        0.28,
        3.02,
        2.56,
        "Reference",
        f"10 positions, every {round(1000 * task.STRIDE * task.DT)} ms\nrelative to the vehicle",
    )
    box(3.35, 3.02, 2.75, "Observation", "tracking error, attitude\nvelocity, action history")
    box(6.62, 3.02, 2.92, "Actor   /   96 × 96", "four bounded commands\n" + task.DIAGRAM[0], True)
    box(
        10.08,
        3.02,
        3.15,
        "Crazyflie   /   CF21B",
        "CTBR → RPM → rigid body\n" + str(task.TICKS) + " motor ticks per action",
    )
    arrow(2.85, 3.65, 3.33, 3.65)
    arrow(6.11, 3.65, 6.59, 3.65)
    arrow(9.56, 3.65, 10.07, 3.65)
    box(0.28, 0.62, 2.56, "Training only", "PPO likelihood ratio\nor 50-step BPTT")
    box(3.35, 0.62, 2.75, "Objective", "tracking, stability and\ncommand regularity")
    box(6.62, 0.62, 2.92, task.DIAGRAM[1], task.DIAGRAM[2], True)
    box(10.08, 0.62, 3.15, "Next state", "actual pose and velocity\nno access to hidden wind")
    arrow(11.6, 3, 11.6, 1.91)
    arrow(10.06, 1.25, 9.57, 1.25)
    arrow(6.6, 1.25, 6.14, 1.25)
    arrow(3.34, 1.25, 2.87, 1.25)
    ax.plot([8.13, 8.13, 4.76], [1.9, 2.45, 2.45], lw=1.6, color=MILD)
    arrow(4.76, 2.44, 4.76, 2.99)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def group_name(label, c):
    return label.replace("-" + str(c["seed"]), "-").rstrip("-")


def load(root, tests):
    configs = {}
    curves = {}
    for path in sorted(root.glob("*/config.json")):
        name = path.parent.name
        c = json.loads(path.read_text())
        c["group"] = group_name(name, c)
        c["best"] = json.loads((path.parent / "best.json").read_text())
        configs[name] = c
        hist = [json.loads(s) for s in (path.parent / "history.jsonl").read_text().splitlines()]
        valid = [r for r in hist if r["section"] == "validation"]
        if valid[-1]["step"] != c["steps"]:
            raise ValueError(f"Incomplete run {name}")
        c["seconds"] = valid[-1]["seconds"]
        curves[name] = (
            np.array([r["step"] * c["window"] * c["envs"] / 1e6 for r in valid]),
            np.array([r["error"] * 100 for r in valid]),
        )
    with (tests / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    if {r["actor"] for r in rows} != {"fixed", *configs}:
        raise ValueError("Evaluate the same set of policies supplied to charts")
    return configs, curves, rows


def summaries(out, configs, rows):
    def grouped(keys, subset):
        d = defaultdict(list)
        for item in subset:
            d[tuple(item[k] for k in keys)].append(item)
        return d

    levels = list(dict.fromkeys(r["level"] for r in rows))
    data = []
    for (label,), trials in grouped(["actor"], rows).items():
        for level in ["all", *levels]:
            part = [
                r
                for r in trials
                if (r["level"] in task.LEVELS if level == "all" else r["level"] == level)
            ]
            assert len(part) == len(task.NAMES) * (len(task.LEVELS) if level == "all" else 1)
            c = configs.get(label, {})
            data.append(
                dict(
                    actor=label,
                    group=c.get("group", label),
                    seed=c.get("seed", 0),
                    level=level,
                    **{k: float(np.mean([float(r[k]) for r in part])) for k in KEYS},
                    seconds=c.get("seconds", 0),
                    samples=c.get("samples", 0),
                )
            )
    write(out / "seeds.csv", data)
    summary = []
    for (name, level), items in grouped(["group", "level"], data).items():
        record = dict(group=name, level=level, seeds=len(items))
        for k in (*KEYS, "seconds", "samples"):
            t = np.array([r[k] for r in items])
            record[k] = float(t.mean())
            if k in ("error", "success", "smooth", "seconds"):
                record[k + "_sd"] = float(t.std(ddof=1)) if len(t) > 1 else 0.0
        summary.append(record)
    write(out / "summary.csv", summary)
    contrasts = []
    for level in ["all", *levels]:
        sub = [r for r in data if r["level"] == level and r["group"] != "fixed"]
        pairs = {g: {r["seed"]: r for r in a} for (g,), a in grouped(["group"], sub).items()}
        for lhs, rhs in task.PAIRS:
            a, b = pairs.get(lhs, {}), pairs.get(rhs, {})
            seeds = sorted(a.keys() & b.keys())
            if not seeds:
                continue
            diff = np.array([a[s]["error"] - b[s]["error"] for s in seeds])
            sd = diff.std(ddof=1) if len(diff) > 1 else 0.0
            contrasts.append(
                dict(
                    a=lhs,
                    b=rhs,
                    level=level,
                    n=len(diff),
                    delta_m=diff.mean(),
                    sd_m=sd,
                    wins=int((diff < 0.0).sum()),
                    paired_seeds=" ".join(map(str, seeds)),
                )
            )
    if contrasts:
        write(out / "contrasts.csv", contrasts)
    return summary


def plot(out, configs, curves, summary):
    names = {g for g in {c["group"] for c in configs.values()} if g in task.PLOT}
    order = [k for k in task.PLOT if k in names]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), layout="constrained")
    for idx, name in enumerate(order):
        runs = [v for k, v in curves.items() if configs[k]["group"] == name]
        x = runs[0][0]
        y = np.stack([t[1] for t in runs])
        color = COLORS[idx]
        a.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.1)
        a.plot(x, y.mean(0), lw=2, marker=".", label=name, color=color)
    a.set(
        title="Validation   /   range across seeds",
        xlabel="Control steps (million)",
        ylabel="Mean position error (cm)",
    )
    a.set_yscale("log")
    a.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    a.legend(frameon=False, fontsize=9, ncol=2)
    y = np.arange(len(order) + 1)
    for i, level in enumerate(task.LEVELS):
        s = {r["group"]: r for r in summary if r["level"] == level}
        pts = [s[k] for k in ["fixed", *order]]
        b.barh(
            y + 0.24 * (1 - i),
            [p["error"] * 100 for p in pts],
            height=0.21,
            color=COLORS[i],
            label=level,
            xerr=[p["error_sd"] * 100 for p in pts],
            error_kw=dict(ecolor=INK, elinewidth=1.3),
        )
    b.set(
        yticks=y,
        yticklabels=["fixed", *order],
        xlabel="Mean position error (cm)",
        title="Held-out flights   /   mean ± one SD across seeds",
    )
    b.legend(frameon=False, fontsize=9)
    for ax in [a, b]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#dbe5ec", lw=0.8)
        ax.set_axisbelow(True)
    fig.savefig(out / "comparison.png", dpi=145)
    plt.close(fig)


def latency(out, summary):
    groups = {r["group"] for r in summary}
    if not any(r["level"] == "lag0" for r in summary):
        return
    chosen = [k for k in ("fixed", *task.LAG) if k in groups]
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5), layout="constrained")
    for i, key in enumerate(chosen):
        rows = [r for r in summary if r["group"] == key and r["level"].startswith("lag")]
        ms = [int(r["level"][3:]) for r in rows]
        for ax, metric in ((a, "success"), (b, "error")):
            ax.plot(
                ms, [r[metric] * 100 for r in rows], color=COLORS[i], marker="o", lw=2, label=key
            )
            ax.set_xticks(ms)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#dbe5ec", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Fixed command delay (ms)")
    a.set(
        title="Stress conditions   /   10-second flights", ylabel="Completion (%)", ylim=(-3, 103)
    )
    a.legend(frameon=False, fontsize=9)
    b.set(title="Mean error   /   includes failure penalty", ylabel="Error (cm)", yscale="log")
    b.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    fig.savefig(out / "latency.png", dpi=145)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="release")
    p.add_argument("--tests", default="release/test")
    p.add_argument("--out", default="outputs/analysis")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    configs, curves, rows = load(Path(a.root), Path(a.tests))
    summary = summaries(out, configs, rows)
    architecture(out / "architecture.png")
    plot(out, configs, curves, summary)
    latency(out, summary)
    best = min(configs, key=lambda k: configs[k]["best"]["loss"])
    (out / "selected.txt").write_text(best + "\n")
    print("Validation-selected actor", best)
    for r in summary:
        if r["level"] == "all":
            print(
                r["group"],
                *(f"{k}={r[k]:.5f}" for k in ("error", "error_sd", "reward", "smooth", "success")),
            )


if __name__ == "__main__":
    main()
