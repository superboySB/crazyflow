"""Plot TensorBoard validation curves, paired outcomes and throughput; write full tables."""

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from . import maps, report

BG = "#091321"
CARD = "#112338"
INK = "#edf5fb"
SOFT = "#a8c5da"
MINT = "#51e1c1"
GOLD = "#ffc666"
BLUE = "#70b7ff"
RED = "#ff866b"
PURPLE = "#d8a6ff"
EDGE = "#29435b"
LABEL = dict(
    route="Route PPO",
    robust="Robust PPO",
    small="Route PPO 2k",
    depth="Depth + route",
    transfer="4-course PPO",
    vision="Depth DAgger",
    imu="State DAgger",
    vision_rl="Depth residual",
    imu_rl="State residual",
    fixed3="Fixed 3",
    fixed5="Fixed 5",
    bend="Curvature",
    fast="Spline + PD",
    mpc="Spline + MPC",
    bc_vision="Depth BC",
    bc_imu="State BC",
)
COLORS = dict(
    route=BLUE,
    robust=MINT,
    small=RED,
    depth=PURPLE,
    transfer=GOLD,
    vision=GOLD,
    imu=PURPLE,
    vision_rl=MINT,
    imu_rl=BLUE,
    bend=RED,
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.facecolor": CARD,
        "figure.facecolor": BG,
        "axes.edgecolor": EDGE,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.labelcolor": SOFT,
        "axes.titleweight": "bold",
        "grid.color": EDGE,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "savefig.dpi": 130,
    }
)


def architecture(path):
    fig = plt.figure(figsize=(14, 7.3))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.axis("off")
    ax.text(0.035, 0.92, "FlightBench", fontsize=23, weight="bold")
    ax.text(
        0.235, 0.923, "/   FROM MAPS TO HELD-OUT FLIGHTS", fontsize=13, color=MINT, weight="bold"
    )
    ax.text(0.965, 0.925, "CRAZYFLOW    CF21B    500 HZ", ha="right", fontsize=11, color=SOFT)

    def card(col, row, color, number, title, *lines):
        x = 0.035 + col * 0.325
        y = 0.536 - row * 0.423
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                0.28,
                0.295,
                boxstyle="round,pad=.008,rounding_size=.015",
                edgecolor=EDGE,
                facecolor=CARD,
                linewidth=1.5,
            )
        )
        ax.text(x + 0.015, y + 0.24, number, weight="bold", color=color, fontsize=11)
        ax.text(x + 0.015, y + 0.181, title, weight="bold", fontsize=15)
        for i, line in enumerate(lines):
            ax.text(x + 0.015, y + 0.127 - 0.043 * i, line, color=SOFT, fontsize=11)

    card(
        0,
        0,
        MINT,
        "01   DATA",
        "Original FlightBench",
        "5 surface clouds  ·  8 courses",
        "5 cm voxels + topology CSV",
        "TO / VO / AOL difficulty",
    )
    card(
        1,
        0,
        MINT,
        "02   OFFLINE PRIOR",
        "Route construction",
        "Smoothed guide + clearance",
        "Cubic B-spline cost and time scaling",
        "4 courses reserved for transfer",
    )
    card(
        2,
        0,
        MINT,
        "03   TRAINING",
        "Privileged PPO",
        "8,192 worlds  ·  32 decisions",
        "Route / depth / robust objective",
        "Teacher labels for DAgger",
    )
    card(
        2,
        1,
        GOLD,
        "04   DEPLOYMENT",
        "Policy alternatives",
        "Route PPO / DAgger + residual PPO",
        "Curvature / B-spline / linear MPC",
        "80 ms command interval",
    )
    card(
        1,
        1,
        GOLD,
        "05   PLANT",
        "Crazyflie CF21B",
        "RPY + thrust  ·  Mellinger controller",
        "Mixing + rotor lag + rigid body",
        "40 Euler steps  ·  mass + wind",
    )
    card(
        0,
        1,
        GOLD,
        "06   EVALUATION",
        "Paired trials",
        "Raw 3D surface checks every 2 ms",
        "Ordered 0.4 m gates + 1.5 m goal",
        "Timing and motion metrics",
    )

    def arrow(p, q, color):
        ax.add_patch(
            FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=15, color=color, linewidth=2)
        )

    for x in (0.325, 0.650):
        arrow((x, 0.68), (x + 0.024, 0.68), MINT)
        arrow((x + 0.024, 0.26), (x, 0.26), GOLD)
    arrow((0.825, 0.495), (0.825, 0.44), MINT)
    ax.text(
        0.035,
        0.048,
        "Validation selects checkpoints.   Paired tests reuse launch draws across methods.",
        color=SOFT,
        fontsize=11,
    )
    fig.savefig(path)
    plt.close(fig)


def panel(ax, title, x, y):
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(True, axis="y")


def curve(ax, x, y, key, style="-"):
    color = COLORS[key]
    y = np.asarray(y)
    ax.fill_between(x, y.min(0), y.max(0), alpha=0.13, color=color, linewidth=0)
    ax.plot(x, y.mean(0), style, color=color, label=LABEL[key], linewidth=2.1)


def training(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.1), layout="constrained")
    fig.suptitle(
        "Validation    /    Three seeds     •     mean and full range", weight="bold", fontsize=16
    )
    panels = [
        (("route", "small", "depth", "robust"), "quality", "A   Matched PPO budgets", "Score"),
        (("vision", "imu"), "success", "B   Imitation on student flights", "Success (%)"),
        (("vision_rl", "imu_rl"), "quality", "C   PPO after DAgger", "Score"),
        (
            ("route", "robust", "transfer"),
            "progress_speed",
            "D   Training-course validation",
            "Effective m/s",
        ),
    ]
    events = {}
    for ax, (keys, field, title, unit) in zip(axes.flat, panels, strict=True):
        panel(ax, title, "Training iteration", unit)
        for key in keys:
            if key not in events:
                events[key] = [
                    EventAccumulator(
                        str(data.root / key / str(s) / "tensorboard"), size_guidance={"scalars": 0}
                    ).Reload()
                    for s in data.seeds
                ]
            traces = [e.Scalars("validation/" + field) for e in events[key]]
            x = np.array([p.step for p in traces[0]])
            y = np.array([[p.value for p in tr] for tr in traces])
            curve(ax, x, y * (100 if field == "success" else 1), key)
        ax.margins(x=0.01, y=0.12)
        if field == "success":
            ax.axvline(100, color=SOFT, ls="--", lw=1)
            ax.axvline(240, color=SOFT, ls="--", lw=1)
            ax.text(105, 12, "BC end", color=SOFT, fontsize=10)
            ax.text(245, 23, "Student only", color=SOFT, fontsize=10)
        ax.legend(ncol=2, loc="lower right")
    fig.savefig(out / "training.png")
    plt.close(fig)


def efficiency(data, out):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), layout="constrained")
    fig.suptitle(
        "Throughput    /    32 decisions per rollout     •     40 physics ticks per decision",
        weight="bold",
        fontsize=15,
    )
    panel(ax[0], "A   Full PPO updates", "Parallel worlds", "Million decisions / s")
    runs = data.scale["results"]
    x = np.arange(len(runs))
    values = np.array([r["batch"] / np.asarray(r["seconds"]) / 1e6 for r in runs])
    med = np.median(values, axis=1)
    ax[0].fill_between(x, values.min(1), values.max(1), color=MINT, alpha=0.18)
    ax[0].plot(x, med, color=MINT, lw=2, marker="o", ms=7)
    ax[0].set_xticks(x, [f"{r['worlds']:,}" for r in runs])
    ax[0].set_ylim(0, max(values.max(), med.max()) * 1.2)
    for a, b in zip(x, med, strict=True):
        ax[0].annotate(
            f"{b:.3f}" if b < 1.0 else f"{b:.2f}",
            (a, b),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
        )
    panel(ax[1], "B   Equal samples per update", "Training time incl. JIT (s)", "Million decisions")
    for key in ("route", "small"):
        for i, r in enumerate(data.history[key]):
            rows = r["history"]
            ax[1].plot(
                [k["train_s"] for k in rows],
                [k["step"] * 0.262144 for k in rows],
                color=COLORS[key],
                alpha=0.85,
                label=LABEL[key] if not i else None,
            )
    ax[1].legend(loc="lower right")
    fig.savefig(out / "scale.png")
    plt.close(fig)


def results(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    fig.suptitle(
        "Independent tests    /    All ordered gates, no surface contact",
        weight="bold",
        fontsize=16,
    )
    left, right = axes
    y = np.array([data.get(k, group="storm").mean(axis=(0, 1)) for k in report.NAMES])
    cmap = mpl.colors.LinearSegmentedColormap.from_list("nav", ["#983f39", "#775735", "#1d665e"])
    left.set_title("A   Storm success per course (%)", pad=15)
    left.imshow(y, vmin=0, vmax=1, cmap=cmap, aspect="auto")
    left.set_xticks(range(8), [v.title() for v in maps.NAMES], rotation=32, ha="right", fontsize=10)
    left.set_yticks(range(len(y)), [LABEL[k] for k in report.NAMES], fontsize=10)
    for (i, j), v in np.ndenumerate(y):
        left.text(j, i, "100" if v == 1 else f"{100 * v:.1f}", ha="center", va="center", fontsize=9)
    panel(
        right,
        "B   Fresh launches, nine wind levels",
        "Steady + gust amplitude / storm amplitude",
        "Success (%)",
    )
    for key in ("route", "robust", "bend", "vision", "imu", "vision_rl", "imu_rl"):
        if data.groups[key][0] in data.wind["results"]:
            curve(
                right,
                data.levels,
                100 * data.severe(key),
                key,
                "--" if key.endswith("_rl") else "-",
            )
    right.set_ylim(-4, 105)
    right.set_xlim(0, data.levels[-1] + 0.02)
    right.legend(ncol=2, loc="lower left")
    fig.savefig(out / "wind.png")
    plt.close(fig)


def tradeoffs(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6), sharey=True, layout="constrained")
    fig.suptitle(
        "Gust trials    /    Conditional motion metrics for 1.5 m finishers",
        weight="bold",
        fontsize=16,
    )
    y = np.arange(len(report.NAMES))
    for ax, (field, title) in zip(
        axes,
        [
            ("speed", "Mean speed  ·  m/s"),
            ("acc", "Acceleration cost  ·  m/s³"),
            ("jerk", "Jerk cost  ·  m/s⁵"),
        ],
        strict=True,
    ):
        x = np.array([np.nanmean(data.get(k, field)) for k in report.NAMES])
        colors = [
            MINT if k in report.PPO else BLUE if k in report.IL or k.startswith("bc_") else GOLD
            for k in report.NAMES
        ]
        ax.barh(y, x, color=colors, height=0.55)
        ax.set_title(title, pad=12)
        ax.grid(axis="x")
        ax.set_xlim(0, x.max() * 1.25)
        for i, v in enumerate(x):
            text = f"{v:.2f}" if v < 100 else f"{v:.0f}"
            ax.text(v + 0.02 * x.max(), i, text, fontsize=10, va="center")
    axes[0].set_yticks(y, [LABEL[k] for k in report.NAMES])
    axes[0].invert_yaxis()
    fig.savefig(out / "motion.png")
    plt.close(fig)


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--scores", type=Path, default=Path("release/test"))
    p.add_argument("--stress", type=Path, default=Path("release/stress"))
    p.add_argument("--out", type=Path, default=Path("outputs/plots"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    data = report.Results(args.root, args.scores, args.stress)
    data.write(args.out / "results.md")
    architecture(args.out / "architecture.png")
    training(data, args.out)
    efficiency(data, args.out)
    results(data, args.out)
    tradeoffs(data, args.out)
    print(args.out)
