"""Check archived RGB against hashes, regenerate aggregates, and test geometric edge cases."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from zuanfeng import camera, task

from .collect import BANDS, HERE
from .geometry import Projection, segment_interval
from .montage import EXAMPLES
from .report import classify, stats

STRINGS = {"band", "view", "border", "frame_blake2b_64", "phase"}


def convert(row):
    def number(k, v):
        if k in STRINGS:
            return v
        if v == "":
            return None
        return float(v) if "." in v or "e" in v else int(v)

    return {k: number(k, v) for k, v in row.items()}


def verify_geometry():
    """Check clipping a line without visible endpoints and true pinhole FoV."""
    np.testing.assert_allclose(segment_interval(np.array([-1.0, 3.0]), np.array([3.0, -1.0])), 0.5)
    assert segment_interval(np.array([-1.0, 2.0]), np.array([-1.0, 2.0])) == 0.0
    p = Projection(np.array([task.WIDTH / 2, task.HEIGHT / 2], np.float32))
    np.testing.assert_allclose(p.focus, 320 / np.sqrt(3), atol=1e-6)
    with mujoco.Renderer(p.m, 480, 640) as renderer:
        for x, view, phase in [
            (-1.5, "full", "approach"),
            (-0.08, "long_only", "approach"),
            (-0.04, "black", "overlap"),
            (0.15, "black", "cleared"),
        ]:
            pose = np.array([x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            rgb = camera.camera_frame(renderer, p.d, pose, 0.0)
            row = p.project(pose, 0.0)
            assert classify(row, np.count_nonzero(rgb[..., 2])) == view
            assert row["phase"] == phase
            np.testing.assert_allclose(row["camera_to_plane_m"], -x - 0.03, atol=1e-7)
            if view == "long_only":
                assert row["bar_count"] == 2 and row["short_visible"] == 0
                assert np.any(rgb[:, 0]) and np.any(rgb[:, -1])
                np.testing.assert_allclose(
                    row["long_plus_pct"], 100 * 2 * 0.05 * np.sqrt(3) / p.length[2], atol=0.0001
                )


def check(out):
    with gzip.open(out / "frames.csv.gz", "rt") as f:
        frames = [convert(row) for row in csv.DictReader(f)]
    with (out / "episodes.csv").open() as f:
        episodes = [convert(row) for row in csv.DictReader(f)]
    expected = json.loads((out / "summary.json").read_text())
    assert len(frames) == 32 * len(episodes)
    assert all(r["received"] == 1 and len(r["frame_blake2b_64"]) == 16 for r in frames)
    assert all(bool(r["lit_pixels"]) == bool(r["bar_count"]) for r in frames)
    assert all(r["first_command_tick"] == 6 * r["frame"] + 5 for r in frames)
    assert all(r["first_overlap_tick"] <= r["last_overlap_tick"] for r in frames)
    for b in BANDS:
        fs = [r for r in frames if r["band"] == b]
        es = [r for r in episodes if r["band"] == b]
        assert len(fs) == len(es) * 32
        assert json.loads(json.dumps(stats(fs, es))) == expected[b]
        for i, r in enumerate(es):
            flight = fs[i * 32 : (i + 1) * 32]
            assert [q["frame"] for q in flight] == list(range(32))
            assert all(
                (q["seed"], q["index"], q["success"]) == (r["seed"], r["index"], r["success"])
                for q in flight
            )
            assert (
                sum(q["view"] not in ("black", "full") and not q["camera_passed"] for q in flight)
                == r["pre_partial"]
            )
    for name in EXAMPLES:
        with np.load(out / f"{name}.npz", allow_pickle=False) as z:
            images = z["rgb"]
        assert images.shape == (32, 480, 640, 3) and images.dtype == np.uint8
        with (out / f"{name}.csv").open() as f:
            trace = [convert(row) for row in csv.DictReader(f)]
        for image, r in zip(images, trace, strict=True):
            assert hashlib.blake2b(image, digest_size=8).hexdigest() == r["frame_blake2b_64"]
            assert int(np.count_nonzero(image[..., 2])) == r["lit_pixels"]
            if not r["lit_pixels"]:
                assert not image.any()
    print(
        "Verified",
        len(episodes),
        "flights,",
        len(frames),
        "frames,",
        len(EXAMPLES) * 32,
        "archived RGB images",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "evidence")
    a = p.parse_args()
    verify_geometry()
    check(a.out)


if __name__ == "__main__":
    main()
