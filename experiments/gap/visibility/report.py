"""Classify every frame of each native episode and compile paired-band summaries."""

import argparse
import csv
import gzip
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .collect import BANDS, BATCH, HERE
from .geometry import Projection


def to_csv(path, rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(out.getvalue().encode(), mtime=0))
    else:
        path.write_text(out.getvalue())


def classify(g, n):
    """Only label a frame empty when the delivered image has no light."""
    if not n:
        return "black"
    if g["full_box_count"] == 4:
        return "full"
    if g["short_visible"] == 0:
        return "long_only"
    if g["short_visible"] == 1:
        return "one_short"
    ends = sum(g[f"short_{s}_status"] == 1 for s in ("plus", "minus"))
    return ["outer_corner", "one_end", "both_ends"][ends]


def episode(p, band, seed, j, proj):
    rows = []
    tilt = float(p["roll"][j])
    result = dict(
        band=band,
        seed=seed,
        index=j,
        gate_deg=round(np.degrees(tilt), 5),
        expert=int(p["expert"][j]),
        success=int(p["success"][j]),
        min_gap_mm=round(float(p["margin"][j]) * 1000, 4),
        first_overlap_tick=int(p["overlap_tick"][j]),
        last_overlap_tick=int(p["exit_tick"][j]),
    )
    for t in range(32):
        x = p["state"][t, j]
        geom = proj.project(x, tilt)
        edges = p["edge"][t, j]
        n = int(p["pixels"][t, j])
        rgb = p["digest"][t, j]
        assert len(rgb) == 16
        roll, pitch = np.degrees(p["rp"][t, j])
        a, b, c, d = p["cmd"][t, j]
        rows.append(
            dict(
                **result,
                frame=t,
                time_s=t * 0.04,
                first_command_tick=t * 6 + 5,
                received=1,
                lit_pixels=n,
                view=classify(geom, n),
                border="".join(ch for ch, v in zip("LRTB", edges) if v) or "-",
                frame_blake2b_64=rgb,
                body_to_plane_m=-x[0],
                camera_passed=int(geom["camera_to_plane_m"] <= 0),
                centre_passed=int(x[0] >= 0),
                roll_deg=roll,
                pitch_deg=pitch,
                cmd_roll_rad=a,
                cmd_pitch_rad=b,
                cmd_yaw_rate_rad_s=c,
                cmd_thrust_frac=d,
                **geom,
            )
        )
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (float, np.floating)):
                r[k] = round(float(v), 7)
    before = [r for r in rows if not r["camera_passed"]]

    def first(subset, cond):
        return next((r["frame"] for r in subset if cond(r)), None)

    result.update(
        frames=len(rows),
        before_camera=len(before),
        pre_full=sum(r["view"] == "full" for r in before),
        pre_partial=sum(r["view"] not in ("full", "black") for r in before),
        pre_black=sum(r["view"] == "black" for r in before),
        pre_long_only=sum(r["view"] == "long_only" for r in before),
        pre_one_short=sum(r["view"] == "one_short" for r in before),
        pre_both_short_cut=sum(
            r["lit_pixels"] > 0 and r["short_plus_status"] < 2 and r["short_minus_status"] < 2
            for r in before
        ),
        black_approach=sum(r["phase"] == "approach" and not r["lit_pixels"] for r in rows),
        black_before_centre=sum(not r["centre_passed"] and not r["lit_pixels"] for r in rows),
        black_while_overlap=sum(r["phase"] == "overlap" and not r["lit_pixels"] for r in rows),
        partial_approach=sum(
            r["phase"] == "approach" and r["view"] not in ("full", "black") for r in rows
        ),
        first_partial=first(rows, lambda r: r["view"] not in ("full", "black")),
        first_black=first(rows, lambda r: r["view"] == "black"),
        first_camera_past=first(rows, lambda r: r["camera_passed"]),
        first_center_past=first(rows, lambda r: r["centre_passed"]),
        first_clear=first(rows, lambda r: r["phase"] == "cleared"),
    )
    return rows, result


def stats(rows, episodes):
    pre = [r for r in rows if not r["camera_passed"]]
    partial = [r for r in pre if r["view"] not in ("full", "black")]
    when = [r["frame"] for r in partial]
    groups = {}
    for mode, fn in [
        ("before_camera", lambda r: not r["camera_passed"]),
        ("past_camera", lambda r: r["camera_passed"]),
        ("before_centre", lambda r: not r["centre_passed"]),
        ("past_centre", lambda r: r["centre_passed"]),
        ("approach", lambda r: r["phase"] == "approach"),
        ("overlap", lambda r: r["phase"] == "overlap"),
        ("cleared", lambda r: r["phase"] == "cleared"),
    ]:
        selected = [r for r in rows if fn(r)]
        groups[mode] = dict(frames=len(selected), view=Counter(r["view"] for r in selected))
    fields = (
        "pre_partial",
        "pre_long_only",
        "pre_one_short",
        "pre_both_short_cut",
        "pre_black",
        "black_approach",
        "black_before_centre",
        "black_while_overlap",
        "partial_approach",
    )
    return dict(
        episodes=len(episodes),
        success=sum(r["success"] for r in episodes),
        frames=len(rows),
        received=sum(r["received"] for r in rows),
        nonzero=sum(r["lit_pixels"] > 0 for r in rows),
        pixel_box_disagreements=sum(bool(r["lit_pixels"]) != bool(r["bar_count"]) for r in rows),
        counts=groups,
        episodes_with={k: sum(bool(r[k]) for r in episodes) for k in fields},
        partial_command_minus_first_overlap_ticks=Counter(
            r["first_command_tick"] - r["first_overlap_tick"] for r in partial
        ),
        partial_command_minus_last_overlap_ticks=Counter(
            r["first_command_tick"] - r["last_overlap_tick"] for r in partial
        ),
        pre_partial_frames_per_flight=Counter(r["pre_partial"] for r in episodes),
        pre_partial_frames_by_index=Counter(when),
        first_black_by_index=Counter(r["first_black"] for r in episodes),
        pre_partial_median_camera_mm=round(
            float(np.median([r["camera_to_plane_m"] for r in partial])) * 1000, 3
        ),
        pre_partial_median_centreline_pct=round(
            float(np.median([r["centreline_pct"] for r in partial])), 3
        ),
        centreline_zero_but_lit=sum(r["centreline_pct"] == 0 and r["lit_pixels"] > 0 for r in pre),
        peak_lit_pixels=max(r["lit_pixels"] for r in rows),
        pre_partial_with_border_pixels=sum(r["border"] != "-" for r in partial),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=HERE / ".work")
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    all_frames, all_episodes = [], []
    tables = {}
    for band in BANDS:
        frames, episodes = [], []
        for path in sorted(a.work.glob(f"{band}-*.npz")):
            key = path.stem.split("-")[1]
            demo = key == "demo"
            with np.load(path) as z:
                p = dict(z)
            assert len(p["roll"]) == (1 if demo else BATCH)
            proj = Projection(p["half"][0])
            for j in range(len(p["roll"])):
                rows, result = episode(p, band, 20261213 if demo else int(key), j, proj)
                if demo:
                    to_csv(a.out / f"{band}-demo.csv", rows)
                else:
                    frames.extend(rows)
                    episodes.append(result)
                    if key == "130770" and (j == 3 or (band == "steep" and j == 0)):
                        to_csv(a.out / f"{band}-{j}.csv", rows)
        if band == "normal":
            to_csv(
                a.out / "normal-ends.csv",
                [r for r in frames if r["seed"] == 130780 and r["index"] == 1],
            )
        tables[band] = stats(frames, episodes)
        print(band, json.dumps(tables[band], indent=2))
        all_frames.extend(frames)
        all_episodes.extend(episodes)
    to_csv(a.out / "frames.csv.gz", all_frames)
    to_csv(a.out / "episodes.csv", all_episodes)
    (a.out / "summary.json").write_text(json.dumps(tables, indent=2) + "\n")


if __name__ == "__main__":
    main()
