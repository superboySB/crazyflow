"""Recreate the release learning curves directly from the TensorBoard event streams."""

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def curves(args):
    mpl.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "juggle",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#163043",
            "axes.labelcolor": "#486475",
            "xtick.color": "#486475",
            "ytick.color": "#486475",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), layout="constrained", facecolor="#F7FAFA")
    stages = (
        (
            Path(args.run),
            "BPTT update",
            (
                ("train/cost", "Intercept cost", "log scale"),
                ("validation/success", "Wind · 10-hit success", "held-out fraction"),
                ("validation/hits", "Wind · valid hits", "mean per flight"),
            ),
        ),
        (
            Path(args.tune_run),
            "ES generation",
            (
                ("validation/quality", "Selection score", "weighted score"),
                ("validation/gust", "Wind · 10-hit success", "held-out fraction"),
                ("validation/lag", "Delay · 10-hit success", "held-out fraction"),
            ),
        ),
    )
    selected = []
    for row, (source, xlabel, panels) in zip(axes, stages, strict=True):
        data = EventAccumulator(str(source / "tensorboard"), size_guidance={"scalars": 0}).Reload()
        best = json.loads((source / "selection.json").read_text())["best"]["step"]
        selected.append(f"{xlabel} {best}")
        for ax, (tag, title, label) in zip(row, panels, strict=True):
            values = data.Scalars(tag)
            ax.set_facecolor("#F7FAFA")
            ax.grid(axis="y", color="#D4E1E6", linewidth=0.7)
            ax.set_title(title, loc="left", weight="bold", pad=12)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(label)
            if tag == "train/cost":
                ax.set_yscale("log")
            ax.plot([v.step for v in values], [v.value for v in values], color="#007D81", lw=1.7)
            ax.axvline(best, color="#D04B18", ls="--", lw=1.5)
    fig.suptitle(
        "SingleJuggle   /   selected " + "  +  ".join(selected),
        x=0.025,
        ha="left",
        weight="bold",
        fontsize=14,
    )
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)
    if output.suffix == ".svg":
        lines = output.read_text().splitlines()
        output.write_text("\n".join(line.rstrip() for line in lines) + "\n")
