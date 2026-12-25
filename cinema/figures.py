"""Plot paired Crazyflow benchmarks directly from the per-episode CSV."""

import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure

INK, MUTED, RULE = "#142c42", "#526b80", "#d9e3eb"
BLUE, ORANGE, TEAL = "#31639b", "#ae521f", "#08786e"


def paired(rows, group, field, values, models):
    """Require exactly the same scene IDs for the models in each comparison."""
    categories = []
    for value in values:
        results = []
        ids = None
        for model in models:
            batch = [
                r
                for r in rows
                if r["group"] == group
                and r["model"] == model
                and r[field] == str(value)
                and (group == "styles" or r["style"] == "track")
            ]
            keys = {
                (r["seed"], r["episode"], r["path"], r["count"], r["speed"], r["stress"])
                for r in batch
            }
            if not batch or len(keys) != len(batch) or (ids is not None and ids != keys):
                raise ValueError(
                    f"Missing, duplicate or unmatched episodes: {group}/{value}/{model}"
                )
            ids = keys

            def total(key):
                return sum(float(r[key]) for r in batch)

            n = len(batch)
            results.append(
                dict(
                    n=n,
                    passed=int(total("passed")),
                    complete=int(total("complete")),
                    first=100 * total("first2_lost") / total("first2_valid"),
                    loss=100 * total("fov_lost") / total("valid"),
                    hidden=100 * total("occluded") / total("valid"),
                    angle=total("frame_deg") / n,
                    rmse=100 * total("position_rmse") / n,
                    speed=float(batch[0]["speed"]),
                )
            )
        categories.append(results)
    return categories


def percent(x):
    """Retain nonzero rates even for a single missed sample."""
    if x == 0:
        return "0%"
    if x < 0.001:
        return "<0.001%"
    return f"{x:.3f}%" if x < 1 else f"{x:.2f}%"


def plot(results: Path, out: Path) -> None:
    """Draw episode counts, pooled frame fractions and episode mean errors."""
    with results.open(newline="") as f:
        rows = list(csv.DictReader(f))
    styles = ("orbit", "approach", "powerloop", "corkscrew")
    counts = (5, 10, 15, 20)
    paths = ("random", "stop", "climb")
    models = ("hard61", "selected", "track32")
    shots = paired(rows, "styles", "style", styles, ("base61", "amp"))
    pillars = paired(rows, "pillars", "count", counts, ("selected", "fixed"))
    stress = paired(rows, "stress", "path", paths, models)

    fig = Figure(figsize=(14.4, 10.8), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1440), ylim=(1080, 0))
    ax.set_axis_off()

    def label(x, y, text, color=INK, size=12, align="left", bold=False):
        ax.text(
            x,
            y,
            text,
            color=color,
            fontsize=size,
            ha=align,
            va="center",
            fontweight="bold" if bold else "normal",
            fontfamily="DejaVu Sans",
        )

    def heading(y, letter, title, names, colors):
        ax.axhline(y - 28, xmin=0.03, xmax=0.97, lw=1.2, color=INK)
        label(44, y, letter, TEAL, 15, bold=True)
        label(88, y, title, INK, 15, bold=True)
        for i, (name, color) in enumerate(zip(names, colors)):
            x = 1242 - (len(names) - i - 1) * 160
            ax.scatter(x, y, s=64, color=color)
            label(x + 16, y, name, color, bold=True)

    def bar(x, y, width, fraction, color):
        ax.barh(y, width, left=x, height=9, color="#e8eff4")
        ax.barh(y, fraction * width, left=x, height=9, color=color)

    heading(59, "A", "Cinematography   /   30 s", ("base61", "amp"), (BLUE, ORANGE))
    heading(443, "B", "Tracking among pillars   /   80 s", ("selected", "fixed"), (TEAL, ORANGE))
    for top, categories, labels, colors in (
        (59, shots, styles, (BLUE, ORANGE)),
        (443, pillars, counts, (TEAL, ORANGE)),
    ):
        filming = categories is shots
        columns = [
            "Maneuver" if filming else "Pillars",
            "Pass / n" if filming else "Complete / n",
            "FoV loss · 0–2 s" if filming else "Occluded",
            "FoV loss · all",
            "Framing angle (°)" if filming else "Completion (%)",
            "Position RMSE (cm)",
        ]
        for j, (x, name) in enumerate(zip([44, 334, 540, 728, 1016, 1386], columns)):
            label(x, top + 45, name, MUTED, 11, "right" if j else "left", True)

        # A single zero-based linear scale for each metric across rows and both policies.
        def maximum(key):
            return max(1e-9, max(d[key] for pair in categories for d in pair))

        for i, (name, pair) in enumerate(zip(labels, categories)):
            mid = top + 92 + i * 71
            ax.axhline(mid - 35, xmin=0.03, xmax=0.97, color=RULE, lw=0.8)
            label(44, mid, str(name).capitalize(), bold=True)
            for k, (d, color) in enumerate(zip(pair, colors)):
                y = mid + (k - 0.5) * 26
                n = d["n"]
                good = d["passed" if filming else "complete"]
                label(334, y, f"{good} / {n}", color, align="right")
                label(540, y, percent(d["first" if filming else "hidden"]), color, align="right")
                label(728, y, percent(d["loss"]), color, align="right")
                value = d["angle"] if filming else d["complete"] * 100 / n
                bar(790, y, 145, value / (maximum("angle") if filming else 100), color)
                label(1016, y, f"{value:.2f}" if filming else f"{value:.1f}", color, align="right")
                bar(1085, y, 220, d["rmse"] / maximum("rmse"), color)
                label(1386, y, f"{d['rmse']:.2f}", color, align="right")

    colors = (BLUE, TEAL, ORANGE)
    heading(827, "C", "Tracking stress tests   /   30 s completion", models, colors)
    for i, (path, data) in enumerate(zip(paths, stress)):
        x = 44 + 460 * i
        label(
            x,
            870,
            f"{path.capitalize()}    ·    speed = {data[0]['speed']:g}",
            MUTED,
            11,
            bold=True,
        )
        for k, (d, color) in enumerate(zip(data, colors)):
            y = 906 + k * 33
            bar(x, y, 304, d["complete"] / d["n"], color)
            label(x + 406, y, f"{d['complete']} / {d['n']}", color, align="right")
    ax.axhline(1004, xmin=0.03, xmax=0.97, lw=1, color=RULE)
    label(
        44,
        1028,
        "Pass requires completion and the maneuver geometry test. FoV loss and occlusion use valid frames, including the first contact frame.",
        MUTED,
        10.5,
    )
    label(
        44,
        1056,
        "Angle and RMSE are episode means. Bars start at zero and end at the panel maximum for each error metric or 100% for completion.",
        MUTED,
        10.5,
    )
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "comparisons.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("assets/results/episodes.csv"))
    parser.add_argument("--out", type=Path, default=Path("assets/media"))
    args = parser.parse_args()
    plot(args.results, args.out)


if __name__ == "__main__":
    main()
