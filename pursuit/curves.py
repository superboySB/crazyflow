"""Build the two-stage training figure from raw TensorBoard event files."""

import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def plot(run, output):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    track = EventAccumulator(str(run / "tracking" / "tensorboard")).Reload()
    guide = EventAccumulator(str(run / "guidance" / "tensorboard")).Reload()

    def line(ax, log, tag, label, color, ratio=1.0):
        events = log.Scalars(tag)
        x = [e.step for e in events]
        y = np.array([e.value for e in events]) * ratio
        ax.plot(x, y, color=color, lw=1.7, label=label)

    line(axes[0], track, "rmse", "Batch", "#95AABD")
    line(axes[0], track, "val_rmse", "Validation", "#155B82")
    line(axes[1], guide, "val/safe_jitter", "Four layouts", "#00796C", 100)
    line(axes[1], guide, "val/safe_grid", "Sampled grid", "#B46524", 100)
    line(axes[2], guide, "val/first", "Mean incl. timeout", "#6350AB", 0.01)
    for i, (ax, title) in enumerate(
        zip(axes, ["Velocity RMSE  /  m/s", "Clean captures  /  %", "First capture  /  s"])
    ):
        stage = "tracking" if i == 0 else "guidance"
        with np.load(run / stage / "best.npz") as ckpt:
            ax.axvline(int(ckpt["step"]), ls=":", color="#455667", lw=1.5, label="Selected")
        ax.set_title(title, fontweight="bold", loc="left", pad=14)
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.grid(axis="y", color="#DCE3EB")
        ax.set_axisbelow(True)
        ax.set_xlabel("BPTT update" if i == 0 else "ES update")
        ax.legend(loc="best", fontsize=9, frameon=False)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
