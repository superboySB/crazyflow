"""Plot the validation lineage and paired camera tests of an exported RGB actor."""

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

INK, MUTED, GRID = "#13283D", "#51677A", "#DAE3E9"
BASE, NEW = "#AAB9C9", "#007E76"
SUITES = ("standard", "narrow", "gust", "combined")
LABELS = ("11 cm", "8 cm", "11 cm · 1.5×", "8 cm · 1.5×")
COLORS = (NEW, "#6454B0", "#2276BE", "#C06022")
Run = dict[str, Any]


def lineage(training: dict[str, Run], best: str) -> list[tuple[str, list[Run]]]:
    """Keep each parent's selected prefix, excluding discarded training after selection."""
    stages = []
    seen = set()
    while True:
        if best in seen:
            raise ValueError(f"Cyclic initialization at {best}")
        seen.add(best)
        run = training[best]
        points = [row for row in run["curve"] if row["step"] <= run["step"]]
        if not points or points[0]["step"] != 0 or points[-1]["step"] != run["step"]:
            raise ValueError(f"Missing validation at the start or selected step of {best}")
        if np.any(np.diff([row["step"] for row in points]) <= 0):
            raise ValueError(f"Non-monotonic updates in {best}")
        stages.append((best, points))
        cfg = run["config"]
        init = Path(cfg.get("init") or "")
        if init.name != "best.npz":
            break
        best = init.parent.name
        digest = cfg.get("init_hash")
        if digest and training[best].get("sha256", digest) != digest:
            raise ValueError(f"Parent hash differs at {best}")
    return stages[::-1]


def validation(ax: Axes, stages: list[tuple[str, list[Run]]]) -> None:
    """Draw unsmoothed validation points without interpolating across restarts."""
    offset = 0
    for stage, (_, points) in enumerate(stages):
        if stage:
            ax.axvline(offset, c=MUTED, linestyle=(0, (3, 3)), lw=1.0, zorder=0)
        steps = np.array([point["step"] for point in points]) + offset
        for key, color, label in zip(("success", *SUITES[1:]), COLORS, LABELS, strict=True):
            values = [100 * point[key] for point in points]
            ax.plot(
                steps,
                values,
                lw=2.1,
                color=color,
                marker="o",
                ms=3.8,
                label=label if not stage else None,
            )
        offset = steps[-1]
    ax.set(xlim=(-0.01 * offset, max(1.0, 1.01 * offset)), ylim=(0, 105))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Cumulative training steps through selected checkpoints", labelpad=7)
    ax.grid(axis="y", color=GRID)
    ax.legend(
        loc="lower left",
        ncol=4,
        frameon=False,
        fontsize=11,
        columnspacing=1.8,
        handlelength=2.0,
        bbox_to_anchor=(0.34, 1.025),
        borderaxespad=0,
    )


def comparison(ax: Axes, rows: dict[tuple[str, str], Run], name: str, title: str) -> None:
    """Align paired successes to the same zero-based scale for both renderers."""
    count = {rows[n, s]["episodes"] for n in ("rgb", name) for s in SUITES}
    if len(count) != 1:
        raise ValueError(f"Unpaired episode counts in {title}")
    y = np.arange(len(SUITES))
    for policy, off, color in [("rgb", -0.17, BASE), (name, 0.17, NEW)]:
        rate = [100 * rows[policy, s]["success"] / rows[policy, s]["episodes"] for s in SUITES]
        bars = ax.barh(y + off, rate, height=0.28, color=color, zorder=2)
        ax.bar_label(
            bars,
            labels=[">99.9%" if 99.95 <= r < 100 else f"{r:.1f}%" for r in rate],
            padding=4,
            fontsize=10.1,
            color=MUTED if policy == "rgb" else NEW,
            fontweight="normal" if policy == "rgb" else "bold",
        )
    ax.set(
        xlim=(0, 115), ylim=(3.53, -0.53), yticks=y, yticklabels=LABELS, xticks=[0, 25, 50, 75, 100]
    )
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.grid(axis="x", color=GRID)
    ax.set_title(title, loc="left", fontsize=14, pad=14, fontweight="bold")
    ax.set_title(
        f"{count.pop():,} flights per condition", loc="right", fontsize=10.5, pad=14, color=MUTED
    )


def draw(root: Path, best: str, output: Path) -> None:
    """Generate an English summary using the archived results only."""
    training = json.loads((root / "training.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    camera = json.loads((root / "camera.json").read_text())
    stages = lineage(training, best)
    digest = training[best].get("sha256")
    names = {r["name"] for r in summary if digest and r.get("sha256") == digest}
    name = best if best in names or not names else min(names)
    evaluation = {(r["name"], r["suite"]): r for r in summary if r["name"] in ("rgb", name)}
    if digest and evaluation[name, "standard"].get("sha256", digest) != digest:
        raise ValueError("Tested RGB actor differs from training export")
    frames = [r for r in camera["summary"] if r["camera"] == "mujoco"]
    if len(frames) != 2 * len(SUITES):
        raise ValueError("Supply one baseline and one candidate with camera_check --suite")
    paired = {("rgb" if r["baseline"] == r["checkpoint"] else name, r["suite"]): r for r in frames}
    for row in camera.get("runs", []):
        actor = "rgb" if row["checkpoint"] == frames[0]["baseline"] else name
        expected = evaluation[actor, "standard"].get("sha256")
        if expected and row.get("sha256") != expected:
            raise ValueError(f"MuJoCo tested a different {actor} checkpoint")
    baseline, candidate = (evaluation[k, "blind"] for k in ("rgb", name))
    if baseline["episodes"] != candidate["episodes"]:
        raise ValueError("Mismatched blackout episodes")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 8,
            "ytick.major.pad": 8,
            "axes.axisbelow": True,
        }
    )
    fig = plt.figure(figsize=(14.4, 9.4), dpi=160, facecolor="white")
    fig.text(0.045, 0.933, "RGB narrow-gap flight", fontsize=23, fontweight="bold")
    fig.text(0.955, 0.938, "Crazyflow   /   success rate", fontsize=12, ha="right", color=MUTED)
    route = "   →   ".join(
        f"{'DAgger' if n == 'dagger' else n}  ({curve[-1]['step']:,})" for n, curve in stages
    )
    fig.text(0.045, 0.892, "Training stages     " + route, fontsize=12, color=MUTED)
    fig.text(0.045, 0.835, "Validation", fontsize=15, fontweight="bold")
    validation(fig.add_axes([0.094, 0.533, 0.858, 0.286]), stages)
    fig.text(0.045, 0.411, "Held-out flights", fontsize=15, fontweight="bold")
    for x, color, label in [(0.594, BASE, "Original RGB"), (0.782, NEW, f"RGB · {best}")]:
        fig.add_artist(
            plt.Rectangle((x, 0.413), 0.024, 0.012, transform=fig.transFigure, color=color)
        )
        fig.text(x + 0.033, 0.411, label, color=INK, fontweight="bold")
    comparison(fig.add_axes([0.128, 0.121, 0.36, 0.214]), evaluation, name, "JAX camera")
    comparison(fig.add_axes([0.6, 0.121, 0.36, 0.214]), paired, name, "MuJoCo camera")
    fig.text(
        0.045,
        0.033,
        "1.5× increases wind and thrust variation. All flights use Crazyflow physics.",
        color=MUTED,
        fontsize=10.4,
    )
    fig.text(
        0.955,
        0.033,
        f"JAX black frames, 11 cm     {baseline['success']:,} → {candidate['success']:,}"
        f" successes in {candidate['episodes']:,} flights",
        ha="right",
        color=MUTED,
        fontsize=10.4,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    """Select an archived RGB policy and render its training and transfer summary."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("docs/rgb2"))
    p.add_argument("--best", default="hardened")
    p.add_argument("--output", type=Path, default=Path("outputs/rgb2.png"))
    args = p.parse_args()
    draw(args.root, args.best, args.output)


if __name__ == "__main__":
    main()
