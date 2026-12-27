"""Recreate the experiment figures directly from the archived arrays and runs."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import report
from .select import CONFIGS

NAMES = {"official": "Published", "primary": "128 worlds", "wide": "256 worlds"}
SCENES = {
    "train": "Matched",
    "demo": "Demo",
    "three": "3 drones",
    "four": "4 drones",
    "five": "5 drones",
    "six": "6 drones",
    "stiff": "Stiffer links",
    "dense": "8 slots",
}
BLUE = "#235B9B"
TEAL = "#007E71"
ORANGE = "#BD5238"
DARK = "#173149"
GRAY = "#576F81"
COLORS = {"official": GRAY, "primary": TEAL, "wide": ORANGE}
STYLE = {
    "axes.spines.left": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.bottom": False,
    "axes.axisbelow": True,
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.titleweight": "bold",
    "axes.titlecolor": DARK,
    "grid.color": "#dde8ed",
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "font.size": 10,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.labelcolor": GRAY,
    "legend.frameon": False,
}


def save(fig, path):
    fig.savefig(path, dpi=155, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def training(args, summary):
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 3.9), layout="constrained")
    for index, (pilot, name) in enumerate(CONFIGS.items()):
        run = report.ledger(args.root / "tuning" / pilot / "31" / "validation.csv")
        score = [v["score"] for v in run]
        axes[0].plot(
            [r["step"] for r in run],
            score,
            label=name.title(),
            lw=2,
            marker="o",
            ms=4,
            c=(BLUE, ORANGE, TEAL)[index],
        )
    axes[0].set(title="Three 60-update pilots  /  score", xlabel="Updates")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=3, fontsize=9)
    for group in ("primary", "wide"):
        histories = [
            report.ledger(args.root / group / str(seed) / "validation.csv")
            for seed in report.SEEDS
        ]
        frames = (
            np.array([r["step"] for r in histories[0]])
            * summary["training"][group][0]["worlds"]
            * 512
            / 1e6
        )
        for ax, key, scale in zip(
            axes[1:], ("delivered", "score"), (100, 1), strict=True
        ):
            values = (
                np.array([[r[key] for r in entries] for entries in histories]) * scale
            )
            ax.plot(frames, values.mean(0), lw=2, label=NAMES[group], c=COLORS[group])
            ax.fill_between(
                frames, values.min(0), values.max(0), alpha=0.14, color=COLORS[group]
            )
            for i, run in enumerate(histories):
                k = np.argmax([r["score"] for r in run])
                ax.scatter(
                    frames[k],
                    values[i, k],
                    c=COLORS[group],
                    s=37,
                    ec="white",
                    lw=1,
                    zorder=3,
                )
    for a in axes:
        a.grid(axis="y")
    axes[1].set(
        title="Validation  /  delivered (%)", xlabel="Training frames, millions"
    )
    axes[2].set(
        title="Validation  /  selection score", xlabel="Training frames, millions"
    )
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.29), ncol=2, fontsize=9)
    axes[2].legend(
        [Line2D([], [], color=DARK, marker="o", lw=0)],
        ["Selected by score"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.29),
        fontsize=9,
    )
    save(fig, args.output / "training.png")


def performance(args, data):
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.55), layout="constrained")
    for i, (ax, key, name) in enumerate(
        zip(
            axes,
            ("success", "delivered", "settled"),
            ("Reached 10 cm", "Safe delivery", "Settled"),
            strict=True,
        )
    ):
        values = np.array(
            [[data["held_out"][s][g][key]["mean"] * 100 for g in NAMES] for s in SCENES]
        )
        ax.imshow(
            values, cmap="GnBu", vmin=min(30, values.min()), vmax=100, aspect="auto"
        )
        for (j, k), x in np.ndenumerate(values):
            ax.text(
                k,
                j,
                f"{x:.1f}",
                ha="center",
                va="center",
                color="white" if x >= 75 else DARK,
                weight="bold",
            )
        ax.set_xticks(range(3), NAMES.values())
        ax.set_yticks(range(8), SCENES.values() if i == 0 else [])
        ax.set_title(name + "   /   %")
    save(fig, args.output / "outcomes.png")


def paired(args, data):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), layout="constrained")
    for i, group in enumerate(("primary", "wide")):
        yy = np.arange(8) + (i - 0.5) * 0.32
        pairs = [data["paired_delivery"][s][group + "_minus_official"] for s in SCENES]
        for key, ax in (("change", axes[0]),):
            lo, hi = np.array([p["conditional_interval"] for p in pairs]).T * 100
            mu = np.array([p[key]["mean"] for p in pairs]) * 100
            ax.hlines(yy, lo, hi, color=COLORS[group], lw=2.6)
            ax.scatter(
                mu,
                yy,
                color=COLORS[group],
                s=50,
                ec="white",
                zorder=3,
                label=NAMES[group],
            )
        axes[1].barh(
            yy, [np.mean(p["gained"]) for p in pairs], height=0.24, color=COLORS[group]
        )
        axes[1].barh(
            yy,
            [-np.mean(p["lost"]) for p in pairs],
            height=0.24,
            color=COLORS[group],
            alpha=0.55,
        )
    for ax in axes:
        ax.axvline(0, c=DARK, lw=0.8)
        ax.set_yticks(range(8), SCENES.values())
        ax.invert_yaxis()
        ax.grid(axis="x")
    axes[0].set(
        title="Safe delivery vs. published  /  percentage points",
        xlabel="95% paired interval, fixed policies",
    )
    axes[1].set(
        title="Different outcomes  /  per 1,000 worlds", xlabel="Lost  ←   →  Gained"
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, args.output / "paired.png")


def feedback(args, data):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5), layout="constrained")
    order = report.EXTRA
    for ax, metric, title in zip(
        axes,
        ("delivered", "pair", "settled"),
        ("Safe delivery", "Pair violation", "Settled"),
        strict=True,
    ):
        for k, group in enumerate(NAMES):
            base = [data["feedback"][scene][group] for scene in order]
            raw = np.array([v["raw"][metric]["mean"] for v in base]) * 100
            protected = np.array([v["guard"][metric]["mean"] for v in base]) * 100
            y = np.arange(4) + (k - 1) * 0.21
            ax.hlines(y, raw, protected, color=COLORS[group], lw=2)
            ax.scatter(
                raw,
                y,
                facecolors="white",
                edgecolors=COLORS[group],
                s=46,
                lw=1.5,
                zorder=3,
            )
            ax.scatter(
                protected,
                y,
                c=COLORS[group],
                s=55,
                ec="white",
                label=NAMES[group],
                zorder=3,
            )
        ax.set_yticks(range(4), [SCENES[x] for x in order])
        ax.set_title(title + "   /   %")
        ax.grid(axis="x")
        ax.invert_yaxis()
    lines, labels = axes[0].get_legend_handles_labels()
    lines.append(Line2D([], [], color=DARK, marker="o", mfc="white", lw=0))
    labels.append("No feedback")
    fig.legend(lines, labels, loc="outside lower center", ncol=4)
    save(fig, args.output / "feedback.png")


def scaling(args, data):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), layout="constrained")
    raw = report.read(args.root / "report" / "throughput.json")["runs"]
    speed = [r["frames_per_s"] / 1e6 for r in raw]
    labels = [str(r["worlds"]) for r in raw]
    axes[0].bar_label(
        axes[0].bar(labels, speed, color=BLUE, width=0.72),
        fmt="%.2f",
        padding=3,
        fontsize=8,
    )
    axes[0].set(
        title="Actor evaluation  /  M frames per s",
        xlabel="Parallel worlds",
        ylim=(0, max(speed) * 1.15),
    )
    for ax, key, title, scale in zip(
        axes[1:],
        ("frames_per_s", "total_s"),
        ("DGPPO update  /  k frames per s", "Training + validation  /  seconds"),
        (1e-3, 1.0),
        strict=True,
    ):
        for i, group in enumerate(("primary", "wide")):
            v = np.array([x[key] for x in data["training"][group]]) * scale
            col = COLORS[group]
            ax.bar(i, v.mean(), color=col, alpha=0.22, width=0.60)
            ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, c=col, lw=2)
            ax.scatter(
                np.arange(-1, 2) * 0.12 + i, v, c=col, s=45, ec="white", zorder=3
            )
            ax.text(
                i,
                v.max() * 1.045,
                f"{v.mean():.1f}",
                ha="center",
                color=col,
                weight="bold",
            )
        ax.set_xticks([0, 1], ["128 worlds", "256 worlds"])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.16)
        ax.set_title(title)
    for ax in axes:
        ax.grid(axis="y")
    save(fig, args.output / "scaling.png")


def drift(args):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7), layout="constrained")
    records = [
        ("primary", ORANGE, "Pilot winner"),
        ("lower", TEAL, "Learning rates × 1/8"),
    ]
    for group, col, title in records:
        folder = args.root / group / "31"
        history = report.ledger(folder / "validation.csv")
        xs = np.array([p["step"] for p in history])
        y = 100 * np.array([p["delivered"] for p in history])
        k = np.argmax([p["score"] for p in history])
        axes[0].plot(xs, y, color=col, lw=2, label=title)
        axes[0].scatter(xs[k], y[k], color=col, edgecolor="white", s=65, zorder=3)
        events = EventAccumulator(
            str(folder / "tensorboard"), size_guidance={"scalars": 0}
        ).Reload()
        for ax, tag in zip(
            axes[1:], ("policy/grad_norm", "policy/entropy"), strict=True
        ):
            points = events.Scalars(tag)
            x = np.array([p.step for p in points])
            raw = np.array([p.value for p in points])
            ax.plot(x, raw, lw=0.9, alpha=0.25, color=col)
            ax.plot(x[2:-2], np.convolve(raw, np.ones(5) / 5, "valid"), lw=2, color=col)
    for ax, title in zip(
        axes,
        ("Validation  /  delivered (%)", "Actor gradient norm", "Policy entropy"),
        strict=True,
    ):
        ax.set(title=title, xlabel="Updates, seed 31")
        ax.grid(axis="y")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    save(fig, args.output / "stability.png")


def figures(args):
    args.output.mkdir(parents=True, exist_ok=True)
    summary = report.results(args.root)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with plt.rc_context(STYLE):
        for draw in (training, performance, paired, feedback, scaling):
            draw(args, summary)
        if summary["lower"] is not None:
            drift(args)
