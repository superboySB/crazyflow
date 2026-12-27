"""Plot the two 100 Hz native SITL traces using only their recorded samples."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#f3f8fa"
MUTED = "#abc1d6"
ACCENT = ("#52dfd4", "#b3a3ff")
MOTORS = ("#52dfd4", "#ffb963", "#d19aff", "#87bffd")
NAMES = ("Official", "Selected")


def render(root: Path, out: Path) -> None:
    """Compare native closed-loop flights on matched axes."""
    runs = []
    for folder in ("official", "trained"):
        with np.load(root / folder / "trace.npz") as data:
            runs.append(
                {
                    key: data[key][600:]
                    for key in ("time", "target", "pos", "actuator_motors", "action", "jax_action")
                }
            )
    for key in ("time", "target"):
        np.testing.assert_array_equal(runs[0][key], runs[1][key])
    t = runs[0]["time"]
    np.testing.assert_allclose(t, np.arange(600, 1800) / 100, atol=2e-6)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "text.color": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.facecolor": "#080f1b",
            "axes.facecolor": "#122134",
            "axes.edgecolor": "#30465c",
            "grid.color": "#30465c",
            "grid.alpha": 0.7,
            "axes.grid": True,
            "axes.axisbelow": True,
            "legend.frameon": False,
        }
    )
    fig = plt.figure(figsize=(14, 9), dpi=130)
    fig.text(0.068, 0.948, "RAPTOR   /   PX4 v1.18.0 SITL", fontsize=21, weight="bold")
    fig.text(
        0.972,
        0.953,
        "100 Hz control     •     2 kHz physics     •     2 scored laps",
        ha="right",
        color=MUTED,
        fontsize=12,
    )
    grid = fig.add_gridspec(
        3,
        2,
        height_ratios=[1.4, 0.95, 0.75],
        left=0.067,
        right=0.972,
        top=0.86,
        bottom=0.077,
        hspace=0.58,
        wspace=0.19,
    )
    path, error = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    rotor = [fig.add_subplot(grid[1, i]) for i in range(2)]
    check = fig.add_subplot(grid[2, :])
    target = runs[0]["target"]
    path.set_title("Flight path", loc="left")
    path.set(xlabel="East (m)", ylabel="North (m)", aspect="equal")
    path.plot(*target[:600, :2].T, "--", lw=1.8, color="#e3edf6", label="Reference", zorder=4)
    error.set_title("3D tracking error", loc="left")
    error.set(xlabel="Simulation time (s)", ylabel="Distance (cm)", xlim=(6, 18))
    check.set_title("Firmware vs JAX on recorded states", loc="left")
    check.set(xlabel="Simulation time (s)", ylabel="Peak |Δ|   (×10⁻⁶)", xlim=(6, 18))
    for i, (run, color, name) in enumerate(zip(runs, ACCENT, NAMES, strict=True)):
        p = run["pos"]
        d = np.linalg.norm(target - p, axis=1) * 100
        rms = np.sqrt(np.mean(d**2))
        path.plot(*p[:, :2].T, color=color, lw=2, label=name)
        error.plot(t, d, lw=1.8, color=color, label=f"{name}   {rms:.2f} cm RMS")
        ax = rotor[i]
        ax.set_title(f"{name}    /    actuator_motors", loc="left", color=color)
        ax.set(xlabel="Simulation time (s)", ylabel="PX4 command", xlim=(6, 12))
        for j, shade in enumerate(MOTORS):
            ax.plot(
                t[:600], run["actuator_motors"][:600, j], lw=1.35, color=shade, label=f"M{j + 1}"
            )
        peak = (
            np.max(np.abs(run["action"] - run["jax_action"]).reshape(-1, 25, 4), axis=(1, 2)) * 1e6
        )
        check.bar(t[::25] + 0.067 + i * 0.112, peak, width=0.103, color=color, label=name)
    lower = min(ax.get_ylim()[0] for ax in rotor)
    upper = max(ax.get_ylim()[1] for ax in rotor)
    for ax in rotor:
        ax.set_ylim(lower, upper)
        ax.legend(
            ncols=4,
            loc="lower right",
            bbox_to_anchor=(1, 1.027),
            fontsize=9,
            columnspacing=0.85,
            handlelength=1.1,
            handletextpad=0.3,
            borderaxespad=0,
        )
    path.legend(
        ncols=3,
        loc="lower right",
        bbox_to_anchor=(1, 1.032),
        fontsize=9,
        columnspacing=0.9,
        handlelength=1.8,
        borderaxespad=0,
    )
    error.set_ylim(0, error.get_ylim()[1] * 1.21)
    error.legend(ncols=2, loc="upper center", fontsize=10)
    check.legend(
        ncols=2, loc="lower right", bbox_to_anchor=(1, 1.025), fontsize=10, borderaxespad=0
    )
    check.text(
        0.5,
        1.055,
        "Maximum across all motors per 250 ms",
        ha="center",
        transform=check.transAxes,
        color=MUTED,
        fontsize=10,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)


def rates(root: Path, out: Path) -> None:
    """Compare tracking and command variation at matched firmware settings."""
    cases = (
        ("test", "100 Hz     1.0×"),
        ("test400", "400 Hz     1.0×"),
        ("test500", "500 Hz     1.0×"),
        ("motor-0.5", "100 Hz     0.5×"),
        ("motor-1.6", "100 Hz     1.6×"),
    )
    rows = []
    for folder in ("official", "trained"):
        rows.append(
            [
                json.loads((root / folder / (name + ".json")).read_text())["flight"]
                for name, _ in cases
            ]
        )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9), dpi=130)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.15, top=0.74, wspace=0.12)
    fig.text(
        0.032, 0.90, "PX4 SITL    /    Command rate and motor response", weight="bold", size=18
    )
    fig.text(
        0.033,
        0.83,
        "100 Hz GRU updates    •    2 kHz physics    •    Logarithmic axes",
        color=MUTED,
        size=11,
    )
    fig.text(0.79, 0.90, "●   Official", color=ACCENT[0], size=12, weight="bold")
    fig.text(0.89, 0.90, "●   Selected", color=ACCENT[1], size=12, weight="bold")
    fig.text(0.078, 0.765, "Rate", ha="center", color=MUTED, size=10, weight="bold")
    fig.text(0.136, 0.765, "Response", ha="center", color=MUTED, size=10, weight="bold")
    measures = (
        ("3D RMS error   (cm)", "rms_3d_m", 100),
        ("Mean command TV   (s⁻¹)", "mean_tv_per_s", 1),
    )
    y = np.arange(len(cases))
    for j, (title, key, scale) in enumerate(measures):
        ax = axes[j]
        values = np.array([[r[key] for r in row] for row in rows]) * scale
        if not np.all(values > 0):
            raise ValueError("A logarithmic comparison requires positive values")
        ax.set_title(title, loc="left")
        ax.set_xscale("log")
        # Leave space for endpoint labels even when the two points nearly coincide.
        span = max(0.5, np.log10(values.max() / values.min()))
        padding = 10 ** (0.23 * span)
        ax.set(
            xlim=(values.min() / padding, values.max() * padding), ylim=(len(cases) - 0.45, -0.55)
        )
        ax.set_yticks(y, [label for _, label in cases] if not j else [])
        ax.tick_params(axis="y", length=0, pad=16)
        ax.grid(visible=False, axis="y")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"{x:g}"))
        ax.axhline(2.5, color="#74859c", ls="--", lw=0.9)
        for i, (a, b) in enumerate(values.T):
            ax.plot([a, b], [i, i], color="#8da0b6", lw=1.6)
            for x, other, color in ((a, b, ACCENT[0]), (b, a, ACCENT[1])):
                side = x > other
                ax.plot(x, i, "o", ms=8, color=color)
                ax.annotate(
                    f"{x:.3f}",
                    (x, i),
                    xytext=(9 if side else -9, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left" if side else "right",
                    color=color,
                    size=10,
                    weight="bold",
                )
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("release/sitl"))
    parser.add_argument("--out", type=Path, default=Path("outputs/px4/control.png"))
    parser.add_argument(
        "--rates", type=Path, help="Draw the five-case comparison from all JSON files"
    )
    options = parser.parse_args()
    render(options.root, options.out)
    if options.rates is not None:
        options.rates.parent.mkdir(parents=True, exist_ok=True)
        rates(options.root, options.rates)
