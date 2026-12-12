"""Reproduce the README loss curves from the two bundled TensorBoard runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SOURCE = Path("assets/yopo/jax")
INK, MUTED, RULE = "#15283e", "#485f75", "#dce5ed"
TRAIN, VALID = "#196ca8", "#bc4d13"


def plot(output: Path) -> None:
    """Plot the logged samples to each selected step, without extra smoothing."""
    runs = json.loads((SOURCE / "training.json").read_text())
    fig = Figure(figsize=(13, 8), facecolor="white")
    axes = fig.subplots(2, 2, sharex="col")
    fig.subplots_adjust(left=0.075, right=0.967, bottom=0.16, top=0.713, wspace=0.23, hspace=0.41)
    fig.text(0.036, 0.932, "YOPO training in JAX", color=INK, fontsize=21, weight="bold")
    fig.text(
        0.036,
        0.884,
        "Each stage uses a different guidance weight and validation forest.",
        color=MUTED,
        fontsize=12,
    )
    for column, (run, title) in enumerate(
        zip(runs, ("Forest training", "Fine-tuning on forests and pillars"), strict=True)
    ):
        stage = column + 1
        config = run["config"]
        steps = run["selected_step"]
        (event,) = (SOURCE / f"tensorboard/stage{stage}").glob("events.out.tfevents.*")
        if hashlib.sha256(event.read_bytes()).hexdigest() != run["event_sha256"]:
            raise ValueError(f"TensorBoard event hash mismatch in {event}")
        data = EventAccumulator(str(event), size_guidance={"scalars": 0}).Reload()
        left = axes[0, column].get_position().x0
        fig.text(left, 0.819, f"Stage {stage}    {title}", color=INK, fontsize=15, weight="bold")
        fig.text(
            left,
            0.78,
            f"Batch {config['batch_size']}    ·    Learning rate {config['learning_rate']:.1e}"
            f"    ·    Perpendicular weight {config['perp_weight']:.2g}",
            color=MUTED,
            fontsize=11,
        )
        for row, (tag, label) in enumerate(
            (("trajectory", "Trajectory cost"), ("score", "Score loss"))
        ):
            ax = axes[row, column]
            for split, color, name in (("Train", TRAIN, "Training"), ("Eval", VALID, "Validation")):
                values = data.Scalars(f"{split}/{tag}")
                x = np.array([v.step for v in values])
                y = np.array([v.value for v in values])
                if x[-1] != steps or not np.isfinite(y).all():
                    raise ValueError(f"Invalid series for {event} {split}/{tag}")
                ax.plot(
                    x / 1000,
                    y,
                    color=color,
                    label=name,
                    marker="o" if split == "Eval" else None,
                    ms=4.6,
                    markeredgewidth=0.65,
                    markeredgecolor="white",
                    lw=1.85 if split == "Eval" else 1.3,
                )
            if tag == "score" and stage == 1:
                ax.set_yscale("log")
                ticks = [0.1, 0.2, 0.5, 1, 2, 5]
                ax.set_yticks(ticks, [str(t) for t in ticks])
                ax.yaxis.set_minor_locator(NullLocator())
                label += "  (log scale)"
            else:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_title(label, loc="left", fontsize=12, color=INK, pad=10)
            ax.set_title(
                f"Validation at {steps // 1000}k    {y[-1]:.4f}",
                loc="right",
                fontsize=11,
                color=VALID,
                pad=10,
            )
            ax.set_xticks(np.linspace(0, steps / 1000, 7))
            ax.margins(x=0.018, y=0.09)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color=RULE, linewidth=0.85)
            ax.tick_params(length=0, pad=6, labelsize=10, colors=MUTED)
        axes[1, column].set_xlabel(
            "Optimizer updates (thousands)", color=MUTED, labelpad=8, fontsize=11
        )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        ncols=2,
        bbox_to_anchor=(0.98, 0.98),
        fontsize=12,
        labelcolor=INK,
        frameon=False,
    )
    fig.text(
        0.036,
        0.035,
        "Training shows 100-update means. Validation uses fixed samples every 1,000 updates. "
        "Each stage starts at update zero.",
        fontsize=11,
        color=MUTED,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, facecolor="white")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/yopo-curves.png"))
    plot(parser.parse_args().output)
