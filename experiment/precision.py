"""Rebuild the final error distributions and verify first-episode pose consistency."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#ac5029", "#087978"]
INK = "#153348"


def check(path):
    with np.load(path, allow_pickle=False) as trial:
        target = trial["goal"]
        pose = trial["pose"]
        length = trial["length"]
        recorded = trial["error"]
        for i in range(pose.shape[1]):
            last = length[i] - 1
            # The first terminal pose may be a reset. Exclude that frame.
            position = np.linalg.norm(pose[:last, i, :3] - target[i, :3], axis=-1)
            np.testing.assert_allclose(position, recorded[:last, i, 0], atol=1e-5)
        return target, trial["final_m"] * 1000, trial["alive"], recorded[:, :, 0] * 1000


def chart(root, out):
    fig, (time, dist) = plt.subplots(1, 2, figsize=(12.4, 5.4))
    fig.subplots_adjust(left=0.082, right=0.98, bottom=0.21, top=0.74, wspace=0.27)
    fig.text(
        0.045,
        0.895,
        "Flycrane    /    Correcting steady-state error",
        weight="bold",
        fontsize=19,
        color=INK,
    )
    fig.text(
        0.045,
        0.823,
        "1.4 kg payload    /    1,024 paired worlds    /    New target seed 60419    /    100 Hz feedback",
        fontsize=11,
        color=INK,
    )
    runs = [check(root / f"extra-{s}-1.4" / "trials.npz") for s in ("plain", "trimmed")]
    np.testing.assert_allclose(runs[0][0], runs[1][0], atol=1e-6)
    valid = runs[0][2][:12] & runs[1][2][:12]
    for name, color, (_, values, _, errors) in zip(
        ("CEM", "CEM + integral feedback"), COLORS, runs, strict=True
    ):
        q = np.quantile(errors[:1998, valid], (0.25, 0.5, 0.75), axis=1)
        t = np.arange(1, 1999) / 100
        time.fill_between(t, q[0], q[2], color=color, alpha=0.15, lw=0)
        time.plot(t, q[1], color=color, lw=2, label=name)
        dist.step(
            np.sort(values),
            np.arange(1, len(values) + 1) * 100 / len(values),
            color=color,
            lw=2,
            where="post",
        )
    for ax in (time, dist):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=INK)
        ax.grid(True, color="#e0e6e9", lw=0.8)
    time.set_xlim(0, 20)
    time.set_yscale("log")
    time.set_xlabel("Flight time (s)")
    time.set_ylabel("Distance to target (mm)")
    time.set_title(
        f"Median and quartiles    /    {valid.sum()} paired traces",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    time.legend(loc="lower left", frameon=False, fontsize=9)
    dist.set_xscale("log")
    dist.set_ylim(-1, 102)
    dist.set_xlabel("Final distance to target (mm)")
    dist.set_ylabel("Cumulative share (%)")
    dist.axvline(100, ls=":", lw=1.5, color=INK)
    dist.set_title(
        "All first episodes    /    Includes early exits",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    fig.text(
        0.045,
        0.035,
        "Left shows paired survivors among 12 recorded traces. Right shows position only. The dotted line marks 100 mm.",
        color=INK,
        fontsize=10,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("release/integral"))
    p.add_argument("--out", type=Path, default=Path("outputs/precision.png"))
    a = p.parse_args()
    chart(a.root, a.out)
