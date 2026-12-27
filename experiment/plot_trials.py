"""Show every paired startup, including episodes that exhausted all retries."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def chart(src, out):
    with src.open() as f:
        records = list(csv.DictReader(f))
    rows = {}
    for r in records:
        key = (r["task"], r["policy"], int(r["seed"]))
        pair = rows.setdefault(key, {})
        if r["controller"] in pair:
            raise ValueError("Duplicate trial")
        pair[r["controller"]] = r
    ink = "#173345"
    fig, ax = plt.subplots(figsize=(12, 8.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(-1, 17.6)
    ax.axis("off")
    fig.subplots_adjust(left=0.027, right=0.995, bottom=0.012, top=0.98)
    ax.text(0.06, 17.05, "UMI-on-Air   /   Gust trials", size=20, weight="bold", color=ink)
    ax.text(
        0.07,
        16.39,
        "Each cell shows outcome, attempts including restarts, and tracking error in mm. All trials use the same restart budget.",
        size=11,
        color=ink,
    )
    for x, txt in (
        (0.08, "Task"),
        (1.30, "Policy"),
        (2.24, "Seed"),
        (3.22, "Original"),
        (6.09, "Learned"),
        (8.99, "Fixed gain"),
    ):
        ax.text(x, 15.69, txt, weight="bold", size=11, color=ink)
    last = ""
    for i, key in enumerate(sorted(rows, key=lambda k: (k[0], k[1] != "EADP", k[2]))):
        task, policy, seed = key
        y = 15.07 - 1.025 * i
        if task != last:
            ax.plot([0.05, 11.82], [y + 0.42, y + 0.42], lw=1, color="#c1cdd2")
            ax.text(0.08, y, task.capitalize(), size=11, color=ink, va="center", weight="bold")
            last = task
        ax.text(1.3, y, policy, size=10.5, color=ink, va="center")
        ax.text(2.24, y, str(seed), size=10.5, color=ink, va="center")
        for j, method in enumerate(("official", "learned", "fixed")):
            x = 3.2 + 2.88 * j
            if method not in rows[key]:
                continue
            r = rows[key][method]
            success = r["success"] == "1"
            tint, text = ("#ddf2ea", "#065d4f") if success else ("#fbe7dc", "#933913")
            status = "OK" if success else "Limit" if r["status"] == "exhausted" else "Fail"
            error = f"{float(r['pre_rmse_mm']):.2f} mm" if r["pre_rmse_mm"] else "no score"
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - 0.32),
                    2.70,
                    0.64,
                    boxstyle="round,pad=.015,rounding_size=.07",
                    linewidth=0,
                    facecolor=tint,
                )
            )
            ax.text(x + 0.1, y, status, weight="bold", fontsize=10, color=text, va="center")
            ax.text(x + 1, y, r["attempts"], fontsize=10, color=text, va="center", ha="center")
            ax.text(x + 2.55, y, error, fontsize=10, color=text, va="center", ha="right")
    ax.text(
        0.08,
        -0.20,
        "Limit = all 64 attempts exhausted. Tracking uses the upstream pre-action per-axis RMSE.",
        size=10,
        color=ink,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=155, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("release/pairs.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/trials.png"))
    args = parser.parse_args()
    chart(args.input, args.out)
