"""Summarize training, paired test routes and uncertainty. No simulator rerun required."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from . import core

PALETTE = ["#75839b", "#de7a13", "#1260bf", "#117b69", "#9d4196", "#c54635", "#26384b"]
INK = "#142d49"
SCENES = {
    "normal": "Normal",
    "gust": "Gust",
    "lag": "10 ms delay",
    "combined": "Gust + delay",
}


def interval(values, index):
    means = np.mean(values[index], axis=-1, dtype=np.float64)
    low, high = np.quantile(means, (0.025, 0.975))
    return [float(low), float(high)]


def contrasts(result, data):
    n = result["episodes"]
    index = np.random.default_rng(2931).integers(0, n, size=(5000, n))
    table = []
    for i, name in enumerate(result["actors"][1:], 1):
        for j, scene in enumerate(result["scenes"]):
            row = dict(name=name, scene=scene)
            for key in ("passes", "survive", "unsafe", "score"):
                delta = data[key][i, j] - data[key][0, j]
                row[key] = dict(
                    delta=float(delta.mean(dtype=np.float64)),
                    ci95=interval(delta, index),
                )
            table.append(row)
    return dict(seed=2931, resamples=len(index), reference="upstream", rows=table)


def style():
    plt.rcParams.update(
        {
            "figure.facecolor": "#f4f7fa",
            "axes.facecolor": "white",
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.titlesize": 13,
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": "#567089",
            "ytick.color": "#567089",
            "axes.edgecolor": "#c8d8e3",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 140,
            "axes.axisbelow": True,
        }
    )


def chart(title, subtitle, nrows=2, ncols=2):
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.6, 8.3), squeeze=False)
    fig.text(0.07, 0.936, title, weight="bold", fontsize=20)
    fig.text(0.07, 0.90, subtitle, fontsize=11, color="#516980")
    fig.subplots_adjust(
        left=0.07, right=0.965, top=0.785, bottom=0.085, wspace=0.22, hspace=0.49
    )
    for ax in axes.ravel():
        ax.grid(axis="y", color="#e6edf5")
    return fig, axes.ravel()


def finish(fig, ax, file):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.06, 0.827),
        frameon=False,
        ncol=len(labels),
    )
    fig.savefig(file, dpi=145)
    plt.close(fig)


def training(source, actors, output):
    fig, axes = chart(
        "Learning waypoint flight with a suspended payload",
        "All horizontal axes count simulator steps. Dots mark each run's validation selection.",
    )
    summary = []
    for i, name in enumerate(actors[1:], 1):
        run = source / name
        cfg = core.read(run / "config.json")
        hist = core.read(run / "history.json")
        val = core.read(run / "selection.json")
        budget = cfg["envs"] * cfg["steps"] / 1e6
        x = np.arange(1, len(hist) + 1) * budget
        color = PALETTE[i % len(PALETTE)]
        for ax, k, title in zip(
            axes[:2],
            ("passing_rate", "crashes_per_kstep"),
            ("Training arrivals per second", "Failures per 1,000 steps (symlog scale)"),
        ):
            raw = np.asarray([r[k] for r in hist])
            window = min(15, len(raw))
            mean = np.convolve(raw, np.ones(window) / window, mode="valid")
            ax.plot(x, raw, color=color, lw=0.55, alpha=0.17)
            ax.plot(x[window - 1 :], mean, color=color, lw=1.9, label=name)
            ax.set(xlabel="Simulation steps (millions)")
            ax.set_title(title, loc="left")
        for ax, k, title in zip(
            axes[2:],
            ("passes", "survive"),
            ("Validation waypoints per route", "Validation survival to 15 s (%)"),
        ):
            scale = 100 if k == "survive" else 1
            ax.plot(
                [r["step"] * budget for r in val["rows"]],
                [r[k] * scale for r in val["rows"]],
                color=color,
                lw=1.8,
                marker="o",
                ms=3,
                label=name,
            )
            ax.scatter(
                val["best"]["step"] * budget,
                val["best"][k] * scale,
                color=color,
                s=90,
                zorder=3,
                edgecolor="white",
                linewidth=1.4,
            )
            ax.set(xlabel="Simulation steps (millions)")
            ax.set_title(title, loc="left")
        summary.append(
            dict(
                name=name,
                best=val["best"],
                training_s=cfg["seconds"],
                training_steps=cfg["training_steps"],
                validation_s=val["seconds"],
                seed=cfg["seed"],
                median_steps_s=float(np.median([r["sps"] for r in hist[1:]])),
            )
        )
    axes[1].set_yscale("symlog", linthresh=0.1)
    ticks = [0, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
    axes[1].set_yticks(ticks, [str(t) for t in ticks])
    axes[1].set_ylim(bottom=0)
    finish(fig, axes[2], output / "learning.png")
    return dict(
        runs=summary, selected=max(summary, key=lambda s: s["best"]["score"])["name"]
    )


def robust(result, raw, output):
    fig, axes = chart(
        "Paired robustness tests in Genesis",
        f"{result['episodes']} new routes per condition, identical for all policies. Each flight ends on the first failure or at 15 s.",
    )
    n = len(result["actors"])
    width = 0.82 / n
    pos = np.arange(len(result["scenes"]))
    for ax, k, scale, title in zip(
        axes,
        ("passes", "survive", "unsafe", "peak_deg"),
        (1, 100, 100, 1),
        (
            "Waypoints per route",
            "Survival to 15 s (%)",
            "Steps above 75 degrees (%)",
            "Mean peak cable angle (degrees)",
        ),
    ):
        for i, name in enumerate(result["actors"]):
            arr = scale * raw[k][i]
            err = arr.std(-1) / np.sqrt(arr.shape[-1])
            ax.bar(
                pos + width * (i - (n - 1) * 0.5),
                arr.mean(-1),
                width=0.91 * width,
                color=PALETTE[i % len(PALETTE)],
                label=name,
                yerr=err,
                capsize=2,
                error_kw={"linewidth": 1, "color": INK},
            )
        ax.set_xticks(pos, [SCENES[s] for s in result["scenes"]])
        ax.set_title(title, loc="left")
    fig.text(
        0.07,
        0.028,
        "Whiskers show one standard error over routes. Matched bootstrap intervals are in paired.json.",
        fontsize=10,
        color="#516980",
    )
    finish(fig, axes[0], output / "robustness.png")


def telemetry(source, output):
    """Compare the recorded 100 Hz flights. Never extend a policy after its first failure."""
    fig, axes = chart(
        "What changed on the same route?",
        "CPU telemetry at 100 Hz. A cross marks the last pre-failure frame. The orange line marks 75 degrees.",
    )
    for col, (mode, route, label) in enumerate(
        (
            ("normal", 0, "Route 0   /   Normal"),
            ("combined", 3, "Route 3   /   Gust + delay"),
        )
    ):
        ax, bottom = axes[col], axes[col + 2]
        for i, name in enumerate(("upstream", "guard-2048")):
            file = source / f"{name}-{mode}-{route}"
            cfg = core.read(file.with_suffix(".json"))
            with np.load(file.with_suffix(".npz"), allow_pickle=False) as rows:
                t = (np.arange(len(rows["xyz"])) + 1) / 100
                for plot, key, style in (
                    (ax, "angle", "default"),
                    (bottom, "passes", "steps-post"),
                ):
                    y = rows[key]
                    color = PALETTE[2 * i]
                    plot.plot(t, y, label=name, color=color, lw=1.4, drawstyle=style)
                    if not cfg["completed"]:
                        plot.scatter(
                            t[-1],
                            y[-1],
                            marker="x",
                            s=60,
                            lw=2,
                            color="#ae3551",
                            zorder=4,
                        )
        ax.axhline(75, color="#de7a13", lw=1, ls="--")
        ax.set_ylim(0, 92)
        ax.set_title(label, loc="left")
        ax.set_ylabel("Cable angle (degrees)")
        bottom.set_ylabel("Passed waypoints")
        bottom.set_ylim(-0.2, 27)
        for plot in (ax, bottom):
            plot.set_xlim(0, 15)
            plot.set_xlabel("Time (s)")
    finish(fig, axes[0], output / "replay.png")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--test", type=Path, default=Path("release/test"))
    parser.add_argument("--output", type=Path, default=Path("outputs/charts"))
    parser.add_argument("--films", type=Path, default=Path("docs/media"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    result = core.read(args.test / "metrics.json")
    style()
    if args.films.exists():
        telemetry(args.films, args.output)
    summary = training(args.source, result["actors"], args.output)
    core.write(args.output / "summary.json", summary)
    print("Top validation score:", summary["selected"])
    with np.load(args.test / "games.npz", allow_pickle=False) as raw:
        robust(result, raw, args.output)
        core.write(args.output / "paired.json", contrasts(result, raw))


if __name__ == "__main__":
    main()
