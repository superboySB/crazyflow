"""Compare direct CTBR policies on the four Ruckig pillar densities."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

COUNTS = (5, 10, 15, 20)
COLORS = ("#3665a5", "#a84f22", "#04796c", "#8156a3", "#b03e64", "#416379")
INK, DIM, LINE = "#142c42", "#4b667e", "#dde6ed"


def summarize(files, models, speed):
    """Pool episode and control-step metrics with their respective denominators."""
    data = defaultdict(dict)
    protocols = set()
    for file in files:
        with file.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if (
                    row["style"] != "track"
                    or row["path"] != "ruckig"
                    or float(row["speed"]) != speed
                    or int(row["count"]) not in COUNTS
                    or (models and row["model"] not in models)
                ):
                    continue
                key = row["model"], int(row["count"])
                seed = int(row["seed"])
                if seed in data[key]:
                    raise ValueError(f"Duplicate summary for {key}, seed {seed}")
                episodes, complete, valid, planned = (
                    int(row[k]) for k in ("episodes", "complete", "valid", "planned")
                )
                visible = float(row["visible_budget_pct"]) * planned / 100
                angle = float(row["frame_deg"])
                if not (
                    0 <= complete <= episodes
                    and episodes > 0
                    and 0 <= valid <= planned
                    and planned > 0
                    and planned % episodes == 0
                    and 0 <= visible <= valid + planned * 1e-8
                    and 0 <= angle <= 180
                ):
                    raise ValueError(f"Invalid denominator or metric in {file}: {key}")
                protocols.add((planned // episodes, float(row["stress"])))
                data[key][seed] = (episodes, complete, planned, visible, valid, valid * angle)
    if not data:
        raise ValueError("No matching Ruckig tracking results for this speed and model list")
    if len(protocols) != 1:
        raise ValueError("Mixed episode durations or perturbation levels")
    names = models or list(dict.fromkeys(model for model, _ in data))
    if len(set(names)) != len(names):
        raise ValueError("Model names must be unique")
    # Shared scenario seeds and episode counts let the panels use one explicit denominator.
    common = None
    results = []
    for count in COUNTS:
        for name in names:
            part = data[name, count]
            cases = {s: r[0] for s, r in part.items()}
            if not cases or (common is not None and common != cases):
                raise ValueError(
                    f"Missing or mismatched scenario counts for {name}, {count} pillars"
                )
            common = cases
            n, done, planned, visible, valid, angle = np.sum(list(part.values()), axis=0)
            results.append(
                (100 * done / n, 100 * visible / planned, angle / valid if valid else np.nan, valid)
            )
    horizon, stress = protocols.pop()
    return names, common, horizon, stress, np.asarray(results)


def plot(files, out, models=None, speed=4.0):
    """Write a grouped comparison with common scales and per-cell sample sizes."""
    names, cases, horizon, stress, values = summarize(files, models, speed)
    n = sum(cases.values())
    m = len(names)
    height = 3.5 + 1.08 * m
    fig = Figure(figsize=(15.6, height), facecolor="white")
    chart = fig.subplots(1, 3)
    fig.subplots_adjust(
        left=0.194, right=0.974, bottom=1.03 / height, top=1 - 1.8 / height, wspace=0.19
    )
    fig.text(
        0.036, 1 - 0.42 / height, "Direct CTBR tracking", fontsize=21, weight="bold", color=INK
    )
    fig.text(
        0.974,
        1 - 0.42 / height,
        f"Ruckig   /   {speed:g} m/s subject speed cap",
        fontsize=14,
        color=INK,
        ha="right",
        weight="bold",
    )
    seeds = ", ".join(map(str, sorted(cases))) if len(cases) <= 3 else f"{len(cases)} total"
    detail = (
        f"{horizon / 50:g} s at 50 Hz     ·     Stress {stress:g}×     ·     "
        f"{n:,} episodes and {horizon * n:,} planned steps per policy and pillar count"
        f"     ·     Scene seeds {seeds}"
    )
    fig.text(0.036, 1 - 0.78 / height, detail, fontsize=11.5, color=DIM)
    ys = np.arange(m * 4) + np.repeat(np.arange(4) * 0.8, m)
    colors = [COLORS[i % m % len(COLORS)] for i in range(len(ys))]
    max_angle = 5 * max(1, np.ceil(np.nanmax(values[:, 2], initial=0) / 5))
    specs = (
        ("Episode completion", "Complete episodes / all episodes", 100),
        ("Subject visible", "Visible steps / all planned steps", 100),
        ("Framing angle", "Mean angle  ·  valid step count", max_angle),
    )
    for k, (ax, (title, subtitle, limit)) in enumerate(zip(chart, specs)):
        ax.set_xlim(0, limit * (1.75 if k == 2 else 1.31))
        ax.set_ylim(ys[-1] + 0.66, -0.66)
        ax.set_yticks([])
        ticks = [0, limit / 2, limit]
        unit = "°" if k == 2 else "%"
        ax.set_xticks(ticks, [f"{v:g}{unit}" for v in ticks])
        ax.tick_params(length=0, labelcolor=DIM, labelsize=10, pad=6)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, linewidth=0.75)
        ax.annotate(
            title,
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 36),
            textcoords="offset points",
            fontsize=14,
            color=INK,
            weight="bold",
        )
        ax.annotate(
            subtitle,
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, 16),
            textcoords="offset points",
            fontsize=10.5,
            color=DIM,
        )
        ax.barh(ys, limit, height=0.48, color="#ebf0f4")
        ax.barh(ys, values[:, k], height=0.48, color=colors)
        for i, (y, value, color) in enumerate(zip(ys, values[:, k], colors)):
            if k == 0:
                ax.text(
                    -0.07 * limit,
                    y,
                    names[i % m],
                    ha="right",
                    va="center",
                    color=color,
                    weight="bold",
                    fontsize=min(10.5, 138 / len(names[i % m])),
                )
            label = f"{value:.2f}{unit}" if np.isfinite(value) else "—"
            if k != 2 and 99.995 <= value < 100:
                label = ">99.99%"
            if k != 2 and 0 < value < 0.005:
                label = "<0.01%"
            ax.text(1.30 * limit, y, label, color=INK, ha="right", va="center", fontsize=10.5)
            if k == 2:
                ax.text(
                    1.75 * limit,
                    y,
                    f"{values[i, 3]:,.0f}",
                    color=DIM,
                    ha="right",
                    va="center",
                    fontsize=10,
                )
        for y in ys[m::m]:
            ax.axhline(y - 0.9, color=LINE, linewidth=0.8)
    for i, count in enumerate(COUNTS):
        chart[0].text(
            -68,
            ys[m * i] + (m - 1) / 2,
            f"{count}",
            color=INK,
            ha="center",
            va="center",
            fontsize=15,
            weight="bold",
        )
    chart[0].annotate(
        "Pillars",
        (-68, 1),
        xycoords=("data", "axes fraction"),
        xytext=(0, 16),
        textcoords="offset points",
        color=DIM,
        fontsize=11,
        ha="center",
        weight="bold",
    )
    fig.text(
        0.036,
        0.26 / height,
        "Visible steps require the subject center to be in view and unoccluded. "
        "Early termination reduces visibility over the planned duration. Angle excludes unflown steps.",
        color=DIM,
        fontsize=10.5,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs", nargs="+", type=Path, help="One or more direct_eval summary.csv files"
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/report.png"))
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--models", nargs="+", help="Policy names in desired order")
    args = parser.parse_args()
    try:
        plot(args.inputs, args.out, args.models, args.speed)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
