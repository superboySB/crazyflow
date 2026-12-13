"""Verify the input stream and plot paired sensor pixels on the same trajectory."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from experiments.gap.fov.infer import Controller
from experiments.gap.fov_native.native import bounds, measure, sensor

HERE = Path(__file__).resolve().parent


def verify(p):
    assert p["mode"] == "raw" and p["width"] in (40, 87)
    assert p["rgb"].shape == (32, 480, 640, 3)
    assert len(p["roi"]) == 32 and p["trace"].shape == (32, 2)
    actor = Controller("raw", None)
    actor.reset()
    for i, rgb in enumerate(p["rgb"]):
        roi = sensor(rgb, int(p["width"]))
        np.testing.assert_array_equal(roi, p["roi"][i])
        angles = p["angles"][i]
        q, edge, peak = measure(roi, *angles)
        np.testing.assert_array_equal([edge, peak], p["trace"][i])
        np.testing.assert_allclose(q, p["q"][i], atol=1e-5)
        gate = bool(edge > 25.5 or peak <= 7.65)
        command = actor.step(q, *angles, gate)
        np.testing.assert_allclose(command, p["actions"][i], atol=2e-5)


def plot(p, path):
    bg, white, gray, gold = "#141b24", "#f2f6fa", "#afbfce", "#ffc24b"
    sy, sx = bounds(int(p["width"]))
    height, width = sy.stop - sy.start, sx.stop - sx.start
    fov = "87° × 58°" if p["width"] == 87 else "81.8° HFOV"
    fig = plt.figure(figsize=(14.4, 11.6), facecolor=bg)
    fig.text(.028, .955, "One flight through a narrow field of view", size=21, weight="bold",
             color=white)
    fig.text(.028, .921, f"MuJoCo RGB    /    Scene {int(p['key'])}, index {int(p['index'])}"
             "    /    The controller receives only the central region outlined in gold.",
             size=12, color=gray)
    grid = fig.add_gridspec(4, 4, left=.139, right=.984, top=.858, bottom=.071,
                            wspace=.035, hspace=.265)
    frames = (4, 5, 6, 8, 10, 14, 15, 16) if p["width"] == 87 else (5, 6, 8, 9, 10, 14, 15, 16)
    for j, i in enumerate(frames):
        r, c = divmod(j, 4)
        upper = fig.add_subplot(grid[r * 2, c])
        lower = fig.add_subplot(grid[r * 2 + 1, c])
        if r == 0:
            lower.set_position(lower.get_position().translated(0, .026))
        else:
            upper.set_position(upper.get_position().translated(0, -.016))
        raw, roi = p["rgb"][i], p["roi"][i]
        for ax, image in ((upper, raw), (lower, roi)):
            ax.imshow(image, interpolation="nearest")
            ax.set_axis_off()
        upper.add_patch(Rectangle((sx.start - .5, sy.start - .5), width, height,
                                      edgecolor=gold, lw=1.3, fill=False))
        upper.set_title(
            f"{p['time_s'][i]:.2f} s     pitch {np.degrees(p['angles'][i, 1]):.1f}°",
            fontsize=12, weight="bold", color=white, pad=8,
        )
        full = np.count_nonzero(raw[..., 2] > 25.5)
        kept = np.count_nonzero(roi[..., 2] > 25.5)
        edge = p["trace"][i, 0] > 25.5
        word = "Edge" if edge else ("Dark ROI" if not kept else "Clear")
        caption = (f"{word}   ·   {100 * (full-kept) / full:.1f}% outside"
                   if full else "Full render dark")
        lower.text(.5, -.112, caption, transform=lower.transAxes, ha="center", fontsize=11,
                   color=gold if edge else gray)
        if not c:
            for ax, text in ((upper, "Full render\n640 × 480\n120° HFOV"),
                             (lower, f"Sensor ROI\n{width} × {height}\n{fov}")):
                ax.text(-.15, .5, text, transform=ax.transAxes, ha="right", va="center",
                        fontsize=12, color=gray, linespacing=1.6)
    fig.text(.028, .014, "Edge = blue > 25.5 in the outer 8 pixels of the ROI.    "
             "Outside = share of full-render blue pixels (> 25.5) excluded by the crop.",
             size=11, color=gray)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def trace(p, path):
    columns = ["frame", "time_s", "roll_deg", "pitch_deg", "cmd_roll_rad", "cmd_pitch_rad",
               "cmd_yaw_rate_rad_s", "thrust_fraction", "full_blue_pixels", "roi_blue_pixels",
               "edge", "dark", "before_overlap_with_delay"]
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for i, t in enumerate(p["time_s"]):
            edge, peak = p["trace"][i]
            writer.writerow([
                i, f"{t:.2f}", *np.degrees(p["angles"][i]), *p["actions"][i],
                np.count_nonzero(p["rgb"][i, ..., 2] > 25.5),
                np.count_nonzero(p["roi"][i, ..., 2] > 25.5),
                int(edge > 25.5), int(peak <= 7.65), int(6 * i + 4 < p["first_overlap"]),
            ])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--example", type=Path, default=HERE / "evidence/example.npz")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    with np.load(args.example) as f:
        values = dict(f)
    verify(values)
    plot(values, args.output)
    trace(values, args.output.with_suffix(".csv"))


if __name__ == "__main__":
    main()
