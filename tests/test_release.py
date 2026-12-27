"""Recompute released metrics and check measured results against the selected policies."""

import csv
import hashlib
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from transport import guard, report, select
from transport import runtime as rt

ROOT = Path("release")
TUNING = ROOT / "tuning"
REPORT = ROOT / "report"
AGENTS = [ROOT / g / str(s) for g in report.GROUPS[1:] for s in report.SEEDS]
PILOTS = [TUNING / n / "31" for n in select.CONFIGS]


def test_pilot_and_feedback_selection():
    assert report.read(TUNING / "selection.json") == select.results(TUNING)
    data = report.read(TUNING / "guard.json")
    assert data["count"] == 256 and data["seed"] == guard.VAL
    assert len({rt.VAL, rt.TEST, guard.VAL, guard.TEST}) == 4
    assert [tuple(v["gains"]) for v in data["rows"]] == guard.GRID
    assert data["gains"] == max(data["rows"], key=lambda row: row["score"])["gains"]


@pytest.mark.parametrize("directory", PILOTS + AGENTS)
def test_training_run(directory):
    perf = report.inspect(directory)
    times = report.read(directory / "timing.json")["seconds_per_update"]
    cfg = report.read(directory / "config.json")["config"]
    stream = EventAccumulator(
        str(directory / "tensorboard"), size_guidance={"scalars": 0}
    ).Reload()
    scores = stream.Scalars("val/score")
    history = report.ledger(directory / "validation.csv")
    for point, row in zip(scores, history, strict=True):
        assert point.step == row["step"]
        assert point.value == pytest.approx(row["score"], abs=2e-7)
        computed = (
            1.6 * row["delivered"]
            + 0.75 * row["settled"]
            + 0.4 * row["team_safe"]
            - 0.2 * row["distance"]
            - 0.1 * row["angle"]
        )
        assert computed == pytest.approx(point.value, abs=2e-7)
    assert max(scores, key=lambda x: x.value).step == perf["step"]
    assert stream.Scalars("frames")[-1].value == perf["frames"]
    assert len(times) == cfg["updates"] == scores[-1].step
    assert np.min(times) > 0
    for tag in stream.Tags()["scalars"]:
        series = stream.Scalars(tag)
        assert np.isfinite([p.value for p in series]).all()
        if "has_nan" in tag:
            assert all(p.value == 0.0 for p in series)
    assert stream.Scalars("policy/grad_norm")[0].value > 0
    if directory in AGENTS:
        assert perf["frames"] == 52428800 and perf["validation_frames"] == 2686976
        assert cfg["updates"] * cfg["worlds"] * 256 / cfg["minibatch"] == 1600
        assert len(scores) == 41
        expected = yaml.safe_load(Path("config/focus.yaml").read_text())
        if directory.parent.name == "wide":
            expected.update(updates=400, worlds=256, check_every=10)
        assert cfg == expected
    else:
        assert perf["frames"] == 3932160 and perf["validation_frames"] == 458752
        assert len(scores) == 7


@pytest.mark.parametrize("mode", ["", "guard", "raw"])
def test_held_out_episode_arrays(mode):
    folder = REPORT / mode
    rows = list(csv.DictReader((folder / "results.csv").read_text().splitlines()))
    scenarios = report.EXTRA if mode else report.MAIN
    assert len(rows) == 7 * len(scenarios)
    labels = {(r["scenario"], r["group"], int(r["seed"])) for r in rows}
    assert labels == {
        (s, g, i) for s in scenarios for g in report.GROUPS for i in report.seeds(g)
    }
    for row in rows:
        g, i, s = row["group"], row["seed"], row["scenario"]
        if g != "official":
            p = ROOT / g / i / "best.npz"
            assert row["checkpoint"] == hashlib.sha256(p.read_bytes()).hexdigest()
            with np.load(p, allow_pickle=False) as w:
                assert int(row["step"]) == int(w["step"])
        assert int(row["test_seed"]) == (guard.TEST if mode else rt.TEST)
        assert (
            row["backend"] == "cpu"
            and int(row["worlds"]) == 1000
            and int(row["parallel"]) == 100
        )
        with np.load(folder / f"{s}-{g}-{i}.npz", allow_pickle=False) as ep:
            for k in ep:
                assert ep[k].shape == (1000,)
                assert float(row[k]) == pytest.approx(ep[k].mean(dtype=np.float64))
            safe = ~(ep["pair"] | ep["payload"] | ep["obstacle"] | ep["extension"])
            np.testing.assert_array_equal(safe, ep["team_safe"])
            np.testing.assert_array_equal(ep["cost"] < 0, safe)
            np.testing.assert_array_equal(ep["minimum"] <= 0.1, ep["success"])
            np.testing.assert_array_equal(safe & ep["success"], ep["delivered"])
            geometric = (ep["disc_clearance"] >= 0) & (ep["poly_clearance"] >= 0)
            np.testing.assert_array_equal(ep["audited"], ep["delivered"] & geometric)
            np.testing.assert_array_equal(ep["missed"], safe & ~geometric)
            assert not (ep["settled"] & ~ep["delivered"]).any()


def test_report_and_throughput():
    summary = report.read(REPORT / "summary.json")
    assert report.results(ROOT) == summary
    throughput = report.read(REPORT / "throughput.json")["runs"]
    assert [item["worlds"] for item in throughput] == [
        32,
        128,
        256,
        512,
        1024,
        2048,
        4096,
    ]
    for v in throughput:
        assert len(v["seconds"]) == 5 and v["median_s"] == np.median(v["seconds"])
        assert v["frames_per_s"] == pytest.approx(v["worlds"] * 256 / v["median_s"])


def frames(name):
    ex = imageio_ffmpeg.get_ffmpeg_exe()
    stat = subprocess.run(
        [
            ex,
            "-hide_banner",
            "-threads",
            "2",
            "-i",
            f"docs/media/{name}.mp4",
            "-f",
            "null",
            "-",
        ],
        close_fds=False,
        capture_output=True,
        check=True,
        text=True,
    )
    assert "30 fps" in stat.stderr and "Video: h264" in stat.stderr
    assert re.findall(r"frame=\s*(\d+)", stat.stderr)[-1] == "256"


def test_original_and_paired_gui_renders():
    clips = yaml.safe_load(Path("config/videos.yaml").read_text())
    videos = report.read(REPORT / "videos.json")
    assert clips.keys() == videos.keys()
    frames("official")
    for name, info in clips.items():
        frames(name)
        frames(name + "-gui")
        row = videos[name]
        assert all(row[k] == v for k, v in info.items())
        assert row["seed"] == 31 and row["group"] == "primary"
        for side in ("before", "after"):
            if info.get("guard"):
                folder = REPORT / ("raw" if side == "before" else "guard")
                agent = "primary-31"
            else:
                folder = REPORT
                agent = "official-0" if side == "before" else "primary-31"
            with np.load(
                folder / f"{info['scenario']}-{agent}.npz", allow_pickle=False
            ) as ep:
                for key in ("team_safe", "success", "delivered", "settled", "agents"):
                    assert ep[key][info["episode"]] == row[side][key]


def test_lower_rate_follow_up():
    cfg = yaml.safe_load(Path("config/focus.yaml").read_text())
    expected = dict(cfg, actor_lr=cfg["actor_lr"] / 8, critic_lr=cfg["critic_lr"] / 8)
    assert yaml.safe_load(Path("config/lower.yaml").read_text()) == expected
    path = ROOT / "lower" / "31"
    assert report.read(path / "config.json")["config"] == expected
    run = report.inspect(path)
    assert run["frames"] == 52428800 and run["validation_frames"] == 2686976
    tb = EventAccumulator(
        str(path / "tensorboard"), size_guidance={"scalars": 0}
    ).Reload()
    score = tb.Scalars("val/score")
    assert len(score) == 41 and max(score, key=lambda e: e.value).step == run["step"]
    assert tb.Scalars("frames")[-1].value == run["frames"]
    with (REPORT / "lower" / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert sorted(r["scenario"] for r in rows) == sorted(report.MAIN)
    for row in rows:
        assert (
            row["checkpoint"]
            == hashlib.sha256((path / "best.npz").read_bytes()).hexdigest()
        )
        assert row["seed"] == "31" and row["test_seed"] == str(rt.TEST)
        with np.load(
            REPORT / "lower" / f"{row['scenario']}-lower-31.npz", allow_pickle=False
        ) as data:
            assert data["delivered"].shape == (1000,)
            np.testing.assert_array_equal(
                data["success"] & data["team_safe"], data["delivered"]
            )
            for k, v in rt.summarize(dict(data)).items():
                assert float(row[k]) == pytest.approx(v)


def test_offline_explorer_tracks_measured_episodes():
    import json

    prefix, suffix = Path("transport/viewer.html").read_text().split("/*EPISODES*/")
    document = Path("docs/media/explorer.html").read_text()
    assert document.startswith(prefix) and document.endswith(suffix)
    records = json.loads(document[len(prefix) : -len(suffix)])
    videos = report.read(REPORT / "videos.json")
    assert [entry["name"] for entry in records] == list(videos)
    for entry in records:
        rec = videos[entry["name"]]
        assert entry["episode"] == rec["episode"] and entry["scene"] == rec["scenario"]
        for k, side in [("left", "before"), ("right", "after")]:
            states = entry[k]
            assert np.shape(states["drone"]) == (256, rec[side]["agents"], 2)
            distance = np.linalg.norm(
                np.array(states["center"]) - entry["goal"][:2], axis=-1
            )
            np.testing.assert_allclose(distance, states["distance"], atol=1e-5)
            assert (np.max(states["cost"]) < 0) == rec[side]["team_safe"]


def test_sparse_lidar_misses_geometry():
    from transport.contact import EPISODE

    row = report.read(ROOT / "reference/contact.json")
    assert row["episode"] == EPISODE and row["test_seed"] == guard.TEST
    with np.load(REPORT / "raw/train-official-0.npz", allow_pickle=False) as arr:
        assert arr["missed"][EPISODE] and arr["delivered"][EPISODE]
        assert row["max_cost"] == pytest.approx(arr["cost"][EPISODE], abs=1e-5)
        assert row["payload_gap_mm"] == pytest.approx(
            arr["poly_clearance"][EPISODE] * 1000, abs=0.001
        )
        assert -0.5 - 0.002 * row["lidar_gap_mm"] == pytest.approx(
            row["max_cost"], abs=1e-5
        )
