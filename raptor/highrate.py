"""Fixed sweep of action smoothing between the 100 Hz GRU state updates."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import official, plant
from .cases import Case
from .evaluate import fly, inputs, metrics, read


def probes():
    rng = np.random.default_rng(881154)
    worlds = [Case()]
    for i in range(32):
        r = rng.uniform(-1, 1, 10)
        s = Case(
            f"gust-{i}",
            "gust",
            up=1 + 0.27 * r[0],
            down=1 + 0.28 * r[1],
            mass=1 + 0.075 * r[2],
            drag=1 + 0.3 * r[3],
            wind_x=0.7 * r[4],
            wind_y=0.7 * r[5],
            wind_z=0.18 * r[6],
            phase=np.pi * r[7],
            offset=0.09 * r[8],
            roll=0.11 * r[9],
        )
        worlds.append(s)
        worlds.append(
            replace(
                s,
                name=f"mixed-{i}",
                group="mixed",
                obs=int(rng.choice([0, 5, 10])),
                vel=int(rng.choice([10, 20, 30])),
                send=int(rng.choice([0, 5, 10])),
            )
        )
    for hz in (100, 200, 400, 500):
        for alpha in (1.0,) if hz == 100 else (0.0, 0.25, 0.50, 0.75, 1.0):
            for case in worlds:
                yield replace(case, hz=hz), alpha


def run(weights, out, hf):
    p, c = plant.load()
    cases, alpha = zip(*probes(), strict=True)
    s = inputs(cases)
    s["intermediate"] = j.array(alpha, dtype=j.float32)
    rows = []
    report = []
    for method, model in (
        ("RAPTOR", official.load_weights()),
        ("JAX BPTT", read(weights)),
        ("HF BPTT", read(hf)),
    ):
        result = jax.device_get(fly(p, c, s, model))
        for i, (case, a) in enumerate(zip(cases, alpha, strict=True)):
            value = metrics(result, i)
            tv = np.mean(result["change"][i]) / 12 if value["complete"] else ""
            rows.append(
                dict(
                    method=method,
                    case=case.name,
                    group=case.group,
                    hz=case.hz,
                    alpha=a,
                    tv_mean_s=tv,
                    **value,
                )
            )
        for hz, a in dict.fromkeys((c.hz, x) for c, x in zip(cases, alpha, strict=True)):
            for group in ("demo", "gust", "mixed"):
                matches = [
                    r
                    for r in rows
                    if (r["method"], r["hz"], r["alpha"], r["group"]) == (method, hz, a, group)
                ]
                cost = [r["penalty_cm"] for r in matches]
                tv = [r["tv_mean_s"] for r in matches if r["complete"]]
                report.append(
                    dict(
                        method=method,
                        hz=hz,
                        alpha=a,
                        group=group,
                        total=len(matches),
                        complete=len(tv),
                        penalty_cm=np.mean(cost),
                        tv_survivors_s=np.mean(tv) if tv else "",
                    )
                )
                if group == "demo":
                    print(method, hz, a, round(float(np.mean(cost)), 4), tv)
    out.mkdir(parents=True, exist_ok=True)
    for name, collection in (("flights", rows), ("summary", report)):
        with (out / f"{name}.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(collection[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(collection)

    chart(out, report)


def chart(out, report):
    import matplotlib.pyplot as plt

    from .charts import finish, title

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.subplots_adjust(left=0.085, right=0.966, top=0.766, bottom=0.088, hspace=0.48, wspace=0.24)
    title(
        fig,
        "Motor oscillations at higher inference rates",
        "Nominal flight in the top row. Bottom row uses the same 32 flights with gusts, mass variation and delayed feedback.",
    )
    for method, color in [("RAPTOR", "#007b9b"), ("JAX BPTT", "#028354"), ("HF BPTT", "#9e4c13")]:
        subset = [row for row in report if row["method"] == method]
        full = [row for row in subset if row["alpha"] == 1 and row["group"] == "demo"]
        blend = [row for row in subset if row["hz"] == 500 and row["group"] == "mixed"]
        for i, rows in enumerate([full, blend]):
            x = [m["hz" if i == 0 else "alpha"] for m in rows]
            ax[i, 0].plot(x, [r["penalty_cm"] for r in rows], label=method, color=color, marker="o")
            ax[i, 1].plot(
                x,
                [r["tv_survivors_s"] if i == 0 else r["complete"] for r in rows],
                label=method,
                color=color,
                marker="o",
            )
            for pane in ax[i]:
                pane.set_xticks(x)
                pane.set_xlabel(
                    ["Inference rate  /  Hz", "Blend fraction between 100 Hz updates"][i]
                )
                pane.grid(color="#e8eef3")
    for pane, name in zip(
        ax.flat,
        [
            "3D tracking error  /  cm",
            "Command variation  /  s⁻¹",
            "500 Hz   /   mean cost including failures, cm",
            "500 Hz   /   flights completed out of 32",
        ],
        strict=True,
    ):
        pane.set_title(name)
    ax[0, 1].set_yscale("log")
    ax[0, 0].set_ylim(bottom=0)
    ax[1, 0].set_ylim(bottom=0)
    ax[1, 1].set_ylim(top=32.5)
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.046, 0.87),
        ncol=3,
    )
    finish(fig, out / "sweep.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("release/selected.npz"))
    parser.add_argument("--hf", type=Path, default=Path("release/stability/actor.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/highrate"))
    a = parser.parse_args()
    run(a.model, a.out, a.hf)
