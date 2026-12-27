"""Build the report from flight-level results, training records and paired resamples."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import ScalarFormatter

from .cases import FREQUENCIES, OBSERVE, SEND
from .suite import SEEDS, load_run

INK = "#162942"
GRAY = "#637186"
PAPER = "#f3f6fa"
COLORS = {
    "RAPTOR": "#007b9b",
    "CTBR": "#7955c3",
    "JAX BPTT": "#028354",
    "CTBR tuned": "#be5914",
    "Fine-tune": "#1e4c96",
    "Scratch": "#903897",
    "Distill": "#bf3c77",
    "Lag BPTT": "#455c19",
    "Rate BPTT": "#9b4921",
    "HF BPTT": "#c82341",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#d9e3ea",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "legend.frameon": False,
        "savefig.dpi": 160,
    }
)


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(out, rows):
    with out.open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def get(rows, **keys):
    return [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]


def vals(rows, key):
    return np.asarray([float(r[key]) if r[key] else np.nan for r in rows])


def summarize(out, rows):
    report = []
    paired = []
    rng = np.random.default_rng(249)
    for hz in FREQUENCIES:
        for group in ("grid", "stress", "mixed", "route", "motor", "velocity", "drop"):
            sub = get(rows, hz=hz, group=group)
            ref = get(sub, method="JAX BPTT")
            if not ref:
                continue
            for m in COLORS:
                items = get(sub, method=m)
                if not items:
                    continue
                assert [v["name"] for v in items] == [v["name"] for v in ref]
                good = get(items, complete=1)
                cost = vals(items, "penalty_cm")
                partial = {
                    "completed": len(good),
                    "total": len(items),
                    "avg_cost_cm": cost.mean(),
                    "p95_cost_cm": np.percentile(cost, 95),
                }
                report.append(
                    dict(
                        method=m,
                        hz=hz,
                        group=group,
                        **partial,
                        survivor_rmse_cm=vals(good, "rmse_cm").mean() if good else "",
                        survivor_z_cm=vals(good, "z_cm").mean() if good else "",
                    )
                )
                if m == "JAX BPTT" or group not in ("stress", "mixed", "route"):
                    continue
                delta = vals(ref, "penalty_cm") - cost
                ci = np.percentile(rng.choice(delta, size=(5000, len(delta))).mean(1), [2.5, 97.5])
                paired.append(
                    dict(
                        comparator=m,
                        group=group,
                        hz=hz,
                        n=len(delta),
                        delta_cm=delta.mean(),
                        lo95_cm=ci[0],
                        hi95_cm=ci[1],
                        jax_lower=int(sum(delta < 0)),
                        equal=int(sum(delta == 0)),
                    )
                )
    write(out / "summary.csv", report)
    write(out / "paired.csv", paired)


def title(fig, name, note):
    fig.text(0.056, 0.955, name, fontsize=18, weight="bold", va="top")
    fig.text(0.056, 0.908, note, color=GRAY, fontsize=10, va="top")


def finish(fig, out):
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def draw_grid(rows, out):
    order = ["RAPTOR", "CTBR", "CTBR tuned", "JAX BPTT", "Lag BPTT"]
    fig, axes = plt.subplots(len(order), 5, figsize=(13.6, 13.4))
    fig.subplots_adjust(left=0.146, right=0.966, top=0.847, bottom=0.115, hspace=0.28, wspace=0.18)
    title(
        fig,
        "How much delay can the closed loop tolerate?",
        "Each cell is one 18 s flight. Values are 3D RMSE in cm over the final 12 s. Dark cells (×) failed a safety limit.",
    )
    cmap = LinearSegmentedColormap.from_list(
        "cm", ["#bcefd8", "#e2f2ed", "#fff4d1", "#efaa67", "#de6b65"]
    )
    cmap.set_bad(INK)
    for i, m in enumerate(order):
        for k, hz in enumerate(FREQUENCIES):
            ax = axes[i, k]
            match = get(rows, method=m, hz=hz, group="grid")
            mat = vals(match, "rmse_cm").reshape(len(OBSERVE), len(SEND))
            im = ax.imshow(mat, cmap=cmap, norm=Normalize(vmin=0, vmax=25), aspect="auto")
            for (y, x), v in np.ndenumerate(mat):
                label = "×" if not np.isfinite(v) else f"{v:.1f}"
                ax.text(
                    x,
                    y,
                    label,
                    fontsize=8,
                    color="white" if not np.isfinite(v) else INK,
                    ha="center",
                    va="center",
                )
            if k == 0:
                ax.set_ylabel(
                    m,
                    rotation=0,
                    ha="right",
                    va="center",
                    weight="bold",
                    color=COLORS[m],
                    labelpad=16,
                )
            if i == 0:
                ax.set_title(str(hz) + " Hz", loc="center")
            ax.set_xticks(range(len(SEND)), SEND)
            ax.set_yticks(range(len(OBSERVE)), OBSERVE)
            ax.tick_params(length=0, labelleft=k == 0, labelbottom=i == len(order) - 1, labelsize=9)
            for border in ax.spines.values():
                border.set_visible(False)
    fig.text(0.022, 0.49, "State delay (ms)", rotation=90, ha="center", va="center", color=GRAY)
    fig.text(0.55, 0.07, "Command delay (ms)", ha="center", color=GRAY)
    cb = fig.colorbar(
        im, cax=fig.add_axes((0.355, 0.033, 0.39, 0.012)), orientation="horizontal", extend="max"
    )
    cb.set_ticks([0, 5, 10, 15, 20, 25])
    finish(fig, out / "delay.png")


def draw_nominal(base, out):
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(left=0.082, right=0.97, top=0.772, bottom=0.095, hspace=0.48, wspace=0.21)
    title(
        fig,
        "The same figure eight, three controllers",
        "Crazyflie 2.1 Brushless   /   100 Hz reference updates   /   500 Hz CTBR rate loop   /   2 kHz physics",
    )
    with np.load(base / "traces.npz") as d:
        mask = d["score"][0]
        t = d["time"][mask] - 6.0
        ref = d["target"][0, mask]
        ax[0, 0].plot(*ref[:, :2].T, color=INK, lw=1.4, ls="--", label="Target")
        for idx, m in enumerate(d["methods"][:3]):
            y = d["pos"][0, idx, mask]
            err = (y - ref) * 100
            c = COLORS[m]
            ax[0, 0].plot(*y[:, :2].T, color=c, lw=1.7, label=m)
            ax[0, 1].plot(t, np.linalg.norm(err, axis=1), color=c, lw=1.6)
            ax[1, 0].plot(t, err[:, 2], color=c, lw=1.5)
            tv = d["tv_acc"][0, idx, mask].reshape(-1, 20)[:, -1]
            ax[1, 1].plot(t[19::20], np.diff(tv, prepend=0) * 5, color=c, lw=1.6)
    ax[0, 0].set(xlabel="x  /  m", ylabel="y  /  m", aspect="equal")
    ax[1, 1].set_yscale("log")
    for k, (a, name) in enumerate(
        zip(
            ax.flat,
            [
                "Flight path",
                "3D tracking error  /  cm",
                "Vertical error  /  cm",
                "Motor command variation  /  s⁻¹",
            ],
            strict=True,
        )
    ):
        a.set_title(name)
        if k:
            a.set(xlim=(0, 12), xlabel="Scored time  /  s")
        a.grid(True, color="#e8eef3", lw=0.8)
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        ncol=4,
        loc="upper left",
        bbox_to_anchor=(0.047, 0.88),
    )
    finish(fig, out / "tracking.png")


def draw_learning(base, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
    fig.subplots_adjust(left=0.087, right=0.971, top=0.72, bottom=0.14, wspace=0.21)
    title(
        fig,
        "Validation during training",
        "Lines show the median of three runs. Bands span the three seeds. The second panel excludes imitation steps.",
    )
    for ax, items, heading in zip(
        axes,
        [["compact", "main", "wide"], ["plain", "long", "large", "fresh", "random"]],
        ["Fixed budget   /   1.68 billion steps", "Starting point and training duration"],
        strict=True,
    ):
        for recipe in items:
            color = {
                "main": "#028354",
                "compact": "#7955c3",
                "wide": "#007b9b",
                "plain": "#be5914",
                "large": "#05829a",
                "long": "#028354",
                "fresh": "#bf3c77",
                "random": "#1e4c96",
            }[recipe]
            runs = []
            for seed in SEEDS:
                cfg, _, history = load_run(base / "runs", f"{recipe}-{seed}")
                valid = [r for r in history if "valid/score" in r]
                runs.append([r["valid/score"] for r in valid])
            x = np.array([r["step"] * cfg["horizon"] * cfg["envs"] / 1e9 for r in valid])
            runs = np.array(runs)
            label = {
                "compact": "2,048",
                "main": "8,192",
                "wide": "32,768",
                "plain": "Fixed plant¹",
                "long": "Long 8k",
                "large": "Long 32k",
                "fresh": "Distill",
                "random": "Random init",
            }[recipe]
            ax.plot(
                x,
                np.median(runs, axis=0),
                color=color,
                label=label,
                marker="o",
                markersize=2.6,
                lw=2,
            )
            ax.fill_between(x, runs.min(0), runs.max(0), color=color, alpha=0.12)
        ax.set_yscale("log")
        ax.set_title(heading)
        ax.set(xlabel="Billion tracking steps", ylabel="Validation score  /  lower is better")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.13), ncol=3, fontsize=9)
        ax.grid(True, which="both", color="#e8eef3", lw=0.8)
    fig.text(
        0.55,
        0.025,
        "¹ Fixed physical parameters, no added wind or latency.",
        fontsize=8.1,
        color=GRAY,
    )
    finish(fig, out / "training.png")


def controls(rows, out):
    fig, ax = plt.subplots(2, 2, figsize=(13.5, 8.8))
    fig.subplots_adjust(left=0.074, right=0.973, top=0.77, bottom=0.1, hspace=0.5, wspace=0.24)
    title(
        fig,
        "Frequency, velocity latency and motor dynamics",
        "Three-dimensional tracking error in cm. Failed samples receive 100 cm each. Dots mark every simulated condition.",
    )
    for m, color in COLORS.items():
        temp = get(rows, method=m)
        if not temp:
            continue
        primary = get(temp, group="grid", obs=0, send=0)
        velocity = get(temp, group="velocity", hz=100)
        motor = get(temp, group="motor", hz=100)
        mixed = [np.mean(vals(get(temp, group="mixed", hz=h), "penalty_cm")) for h in FREQUENCIES]
        for pane, y in zip(
            ax.flat,
            [
                vals(primary, "penalty_cm"),
                vals(velocity, "penalty_cm"),
                vals(motor, "penalty_cm"),
                mixed,
            ],
            strict=True,
        ):
            pane.plot(np.arange(len(y)), y, color=color, marker="o", label=m, lw=1.8, ms=4)
    motors = ["0.5 / 0.5", "0.65 / 0.8", "0.8 / 0.65", "1 / 1", "1.3 / 1.3", "1.6 / 1.6"]
    names = [
        "Nominal   /   decision rate in Hz",
        "100 Hz   /   velocity-only delay in ms",
        "100 Hz   /   motor coefficients, rise and fall",
        "Combined stress   /   decision rate in Hz",
    ]
    for pane, head, cats in zip(
        ax.flat, names, [FREQUENCIES, [0, 10, 20, 30, 40], motors, FREQUENCIES], strict=True
    ):
        pane.set_title(head)
        pane.grid(True, color="#e8eef3")
        pane.set_xticks(np.arange(len(cats)), cats, fontsize=9)
        pane.set_ylim(bottom=0)
        pane.set_ylabel("Error with penalty  /  cm")
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        ncol=9,
        loc="upper left",
        bbox_to_anchor=(0.047, 0.87),
        fontsize=8.1,
    )
    finish(fig, out / "conditions.png")


def structure(out):
    fig, ax = plt.subplots(figsize=(14, 7.9))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(0, 14), ylim=(0, 8))
    ax.axis("off")
    title(
        fig,
        "One vehicle model, two control paths",
        "22 inputs to four motor actions   /   Body rates and collective thrust   /   Shared plant, sensor and command delays",
    )

    def box(x, y, width, name, note, color=INK):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                1.02,
                boxstyle="round,pad=.04,rounding_size=.12",
                edgecolor=color,
                facecolor=PAPER,
                lw=1.25,
            )
        )
        ax.text(x + 0.15, y + 0.66, name, fontsize=11, weight="bold", color=color, va="center")
        ax.text(x + 0.15, y + 0.30, note, fontsize=9.2, color=GRAY, va="center")

    def arrow(x, y, u, v, color=GRAY):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.45, shrinkA=0, shrinkB=0),
        )

    blue = COLORS["RAPTOR"]
    purple = COLORS["CTBR"]
    green = COLORS["JAX BPTT"]
    box(0.8, 3.89, 2.35, "Reference + state", "Position, velocity, yaw")
    box(3.95, 5, 2.55, "RAPTOR actor", "22 → 16 → GRU 16 → 4", blue)
    box(7.15, 5, 2.62, "Motor mapping", "Clipped actions → RPM", blue)
    box(3.95, 2.77, 2.55, "CTBR outer loop", "Body rates + thrust", purple)
    box(7.15, 2.77, 2.62, "Mellinger + mixer", "500 Hz  /  four motors", purple)
    box(10.64, 3.89, 2.7, "Command FIFO", "Delays the target RPM")
    box(10.64, 0.82, 2.7, "Crazyflow plant", "cf21B_500  /  2 kHz", green)
    box(6.84, 0.82, 2.91, "State + motor response", "Position, attitude, RPM", green)
    box(0.8, 0.82, 3.35, "Observation FIFO", "State or velocity-only delay")
    for y, c in [(5.51, blue), (3.28, purple)]:
        arrow(3.22, 4.4, 3.88, y, c)
        arrow(6.57, y, 7.07, y, c)
        arrow(9.84, y, 10.56, 4.4, c)
    arrow(11.99, 3.82, 11.99, 1.91)
    arrow(10.57, 1.33, 9.82, 1.33, green)
    arrow(6.77, 1.33, 4.23, 1.33)
    arrow(1.98, 1.91, 1.98, 3.81)
    ax.text(4.0, 6.39, "JAX inference or PX4 mc_raptor over uORB", weight="bold", color=blue)
    ax.text(4.0, 4.36, "Same reference, clock and external disturbances", color=GRAY)
    ax.text(5.5, 1.55, "Feedback", ha="center", color=GRAY)
    ax.text(12.13, 2.81, "0–30 ms", color=GRAY)
    finish(fig, out / "architecture.png")


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--input", type=Path, default=Path("release"))
    arg.add_argument("--out", type=Path, default=Path("outputs/charts"))
    arg.add_argument("--runs", type=Path, default=Path("release"))
    a = arg.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = load(a.input / "metrics.csv")
    summarize(a.out, rows)
    draw_grid(rows, a.out)
    draw_nominal(a.input, a.out)
    controls(rows, a.out)
    structure(a.out)
    draw_learning(a.runs, a.out)


if __name__ == "__main__":
    main()
