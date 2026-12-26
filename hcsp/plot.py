"""Read TensorBoard events and the solved game, without re-running training."""

import json

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def plot(args):
    run = args.run
    strategy = json.loads((run / "strategy.json").read_text())
    events = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0}).Reload()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.15), layout="constrained")
    fig.set_facecolor("#f3f7fb")
    ink = "#0b2439"
    blue, orange = "#136994", "#cf561f"

    def series(axis, name, color, label):
        scalars = events.Scalars(name)
        axis.plot(
            [v.step for v in scalars], [v.value for v in scalars], color=color, lw=1.5, label=label
        )
        return scalars

    series(axes[0], "train/loss", "#94b6c7", "Training")
    curve = series(axes[0], "validation/loss", blue, "Validation")
    best = min(curve, key=lambda v: v.value)
    axes[0].scatter(
        [best.step],
        [best.value],
        edgecolors="white",
        color=orange,
        zorder=5,
        s=58,
        label=f"Best at {best.step}",
    )
    axes[0].set_yscale("log")
    axes[0].set_title("01   Contact objective")
    series(axes[1], "validation/rally", blue, "General intercept")
    series(axes[1], "validation/serve", orange, "Serve")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("02   Intercepts within tolerance")
    for a in axes[:2]:
        a.grid(alpha=0.15)
        a.set_xlabel("BPTT updates")
        a.legend(frameon=False, fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
    matrix = np.array(strategy["payoff"])
    labels = [
        f"{s.split('/')[0][0].upper()} / {s.split('/')[1][0].upper()}" for s in strategy["order"]
    ]
    ax = axes[2]
    ax.set_title("03   Match payoff")
    ax.imshow(matrix, cmap="RdBu", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(6), labels, fontsize=9)
    ax.set_yticks(np.arange(6), labels, fontsize=9)
    ax.set_xlabel("Opponent   ·   attack / defense")
    ax.set_ylabel("Team   ·   attack / defense")
    for (i, k), value in np.ndenumerate(matrix):
        ax.text(
            k,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=9,
            color="white" if abs(value) > 0.6 else ink,
        )
    for a in axes:
        a.title.set_color(ink)
        a.title.set_fontweight("bold")
        a.title.set_fontsize(13)
        a.title.set_y(1.02)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=140)
    plt.close(fig)
