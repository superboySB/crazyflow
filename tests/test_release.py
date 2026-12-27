"""Published policies, event files, independent holdouts, and physical replay checks."""

import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from crazyflow.calibration import load_calibration
from formation import imagine, log, plant, policy, report, search, task, video

RELEASE = Path("release")
RESULTS = RELEASE / "report"


def read(path):
    return json.loads(path.read_text())


def events(directory):
    return EventAccumulator(str(directory / "tensorboard"), size_guidance={"scalars": 0}).Reload()


@pytest.mark.parametrize("method", report.TRAINED)
def test_selected_checkpoint_agrees_with_tensorboard_validation_and_config(method):
    controls = load_calibration()
    rows = read(RESULTS / f"{method}.json")["rows"]
    filename = {"wide": "wide", "ultra": "ultra", "mabptt": "mabptt"}.get(method, "training")
    config = yaml.safe_load(Path(f"config/{filename}.yaml").read_text())
    if method == "stencil":
        config["sensor"] = "stencil"
    if method in ("original", "selected"):
        config["aux"] = False
    if method == "selected":
        config["weights"] = read(RELEASE / "search/selection.json")["weights"]
    for row, seed in zip(rows, report.SEEDS, strict=True):
        folder = RELEASE / method / str(seed)
        actor, tables, sensor, _, meta = report.load_run(RELEASE, method, seed, controls)
        assert tables == list(controls)
        assert sensor == config["sensor"]
        assert read(folder / "config.json")["training"] == config
        assert log.read(folder / "best.npz")[1] == read(folder / "config.json")
        assert all(row[key] == v for key, v in meta.items())
        assert row["timing"]["frames"] == 884_736_000
        assert 0 < row["timing"]["effective_decisions"] <= row["timing"]["frames"] / task.PER_ACTION
        init = policy.networks(seed)[0]
        assert sum(x.size for x in jax.tree.leaves(actor)) == 609
        assert any((v != w).any() for v, w in zip(jax.tree.leaves(actor), jax.tree.leaves(init)))
        stream = events(folder)
        scores = stream.Scalars("val/score")
        data = report.table(folder / "validation.csv")
        assert len(data) == 25
        for point, record in zip(scores, data, strict=True):
            assert point.step == record["step"] and point.value == record["score"]
            same = (
                record["success"]
                + 0.08 * record["close_formation"]
                - 0.25 * record["slot_error"]
                - 0.30 * record["motor_change"]
            )
            assert abs(same - record["score"]) < 2e-7
        assert max(scores, key=lambda s: s.value).step == row["step"]
        assert stream.Scalars("frames")[-1].value == row["timing"]["frames"]
        assert stream.Scalars("train/gradient")[-1].value > 0


@pytest.mark.parametrize("method", (*report.TRAINED, *report.BASELINES))
def test_held_out_raw_episodes_against_summary(method):
    report_data = read(RESULTS / f"{method}.json")
    assert report_data["test_seed"] == report.SEED and report_data["test_size"] == 1024
    with np.load(RESULTS / f"{method}.npz", allow_pickle=False) as arrays:
        for row in report_data["rows"]:
            expected = report.SUITES if method in ("full", "mabptt") else report.MAIN
            assert set(row["suites"]) == set(expected)
            for suite, metrics in row["suites"].items():
                assert metrics["episodes"] == (1 if suite == "open" else 1024)
                ep = {
                    key: arrays[f"{row['seed']}_{suite}_{key}"]
                    for key in (
                        "success",
                        "buffered",
                        "clean",
                        "column",
                        "ball",
                        "formed",
                        "stable",
                        "slot_error",
                        "column_min",
                        "ball_min",
                        "pair_min",
                        "min_y",
                        "max_x",
                        "motor_change",
                    )
                }
                for key, v in ep.items():
                    assert v.shape == (metrics["episodes"],) and np.isfinite(v).all()
                    if key in metrics:
                        result = v.sum() if v.dtype == bool else v.mean(dtype=np.float64)
                        np.testing.assert_allclose(metrics[key], result, atol=1e-8)
                np.testing.assert_array_equal(
                    ep["success"], ep["clean"] & (ep["min_y"] > 40) & ep["formed"] & ep["stable"]
                )
                np.testing.assert_array_equal(ep["column"], ep["column_min"] < 0.15)
                np.testing.assert_array_equal(ep["ball"], ep["ball_min"] < 0.15)
                buffered = (
                    ep["success"]
                    & (ep["slot_error"] < 0.20)
                    & (ep["max_x"] < 2.5)
                    & (ep["column_min"] >= 0.22)
                    & (ep["ball_min"] >= 0.22)
                    & (ep["pair_min"] >= 0.40)
                )
                np.testing.assert_array_equal(ep["buffered"], buffered)


def test_search_accounts_for_all_candidates_and_selects_validation_maximum():
    folder = RELEASE / "search"
    data = report.table(folder / "weights.csv")
    scores = events(folder).Scalars("score")
    assert len(scores) == len(data) == 20
    for event, record, weights in zip(scores, data, search.candidates(20), strict=True):
        np.testing.assert_allclose(
            weights, [record["w_" + name] for name in search.NAMES], atol=1e-9
        )
        assert event.step == record["index"] and event.value == record["score"]
    winner = read(folder / "selection.json")
    assert winner["index"] == max(scores, key=lambda x: x.value).step
    np.testing.assert_allclose(winner["weights"], search.candidates(20)[winner["index"]])
    assert winner["frames"] == 20 * 32 * 2048 * 900


def test_world_is_validation_selected_and_shared_with_inclusive_budget():
    folder = RELEASE / "world"
    best = min(events(folder).Scalars("position_5"), key=lambda x: x.value)
    with np.load(folder / "best.npz", allow_pickle=False) as model:
        assert best.step == model["step"] and best.value == model["result"]
    audit = read(RESULTS / "drift.json")
    assert audit["world"] == report.digest(folder / "best.npz")
    assert len(audit["rows"]) == 6
    for seed, capped in zip(report.SEEDS, audit["inclusive_mixed"], strict=True):
        method = RELEASE / "mabptt" / str(seed)
        timing = read(method / "timing.json")
        assert timing["world"]["sha256"] == audit["world"]
        assert timing["world"]["frames"] == 2304 * 900
        assert capped["frames"] <= timing["frames"]
        assert capped["allowed"] == 230 and capped["step"] <= 230
        paths = [p for p in method.glob("*.npz") if report.digest(p) == capped["sha256"]]
        assert len(paths) == 1


def test_imagination_step_uses_frozen_model_not_plant(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("Imagined update may not step physical dynamics")

    monkeypatch.setattr(plant, "advance", fail)
    cfg = yaml.safe_load(Path("config/mabptt.yaml").read_text())
    model, _ = log.read(RELEASE / "world/best.npz")
    init, step = imagine.create(dict(cfg, batch=8), load_calibration(), model)
    before = init(31)
    after, stats = step(before, jax.random.key(64), 10, 2, 0.5)
    assert all(jnp.isfinite(v) for v in stats.values())
    assert stats["gradient"] > 0
    assert any(
        (x != y).any() for x, y in zip(jax.tree.leaves(before[0]), jax.tree.leaves(after[0]))
    )


def test_measured_throughput_is_median_synchronized_update():
    rows = read(RESULTS / "throughput.json")["rows"]
    assert [r["batch"] for r in rows] == [128, 512, 1024, 2048, 4096, 8192, 16384]
    for r in rows:
        assert len(r["seconds"]) == 5 and min(r["seconds"]) > 0
        assert r["median"] == np.median(r["seconds"])
        assert r["task_frames_per_sec"] == r["batch"] * task.STEPS / r["median"]


def test_all_replays_complete_and_match_batched_evaluation():
    records = read(RESULTS / "videos.json")
    assert records.keys() == video.CASES.keys()
    with np.load(RESULTS / "full.npz", allow_pickle=False) as ep:
        for key, (name, index, _) in video.CASES.items():
            row = records[key]
            assert row["suite"] == name and row["index"] == index
            assert row["success"] == (key != "failure")
            for field in ("success", "ball_min", "column_min", "slot_error", "min_y"):
                expected = ep[f"31_{name}_{field}"][index]
                np.testing.assert_allclose(row[field], expected, rtol=0, atol=2e-4)
            check = subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-hide_banner",
                    "-threads",
                    "2",
                    "-i",
                    f"docs/media/{key}.mp4",
                    "-f",
                    "null",
                    "-",
                ],
                close_fds=False,
                capture_output=True,
                check=True,
                text=True,
            )
            assert re.search(r"Video: h264.*1280x720.*25 fps", check.stderr)
            assert re.findall(r"frame=\s*(\d+)", check.stderr)[-1] == "450"


def test_robustness_curve_zero_lag_reproduces_published_denominators():
    from formation import stress

    for name in stress.METHODS:
        raw = read(RESULTS / f"stress-{name}.json")
        regular = read(RESULTS / f"{name}.json")
        assert raw["count"] == regular["test_size"] == report.TEST_SIZE
        assert raw["seed"] == report.SEED and raw["suite"] == "dense"
        for trial, original in zip(raw["rows"], regular["rows"], strict=True):
            assert trial["seed"] == original["seed"] and trial["step"] == original["step"]
            assert trial["cases"].keys() == stress.CASES.keys()
            for field in ("success", "clean", "column", "ball", "crash", "pair"):
                assert trial["cases"]["base"][field] == original["suites"]["dense"][field]


def test_stencil_first_contacts_from_published_episodes():
    from formation import visibility

    data = read(RESULTS / "visibility.json")["results"]
    with np.load(RESULTS / "stencil.npz", allow_pickle=False) as arrays:
        for case in ("mixed", "dense"):
            match = data[case]
            for seed, row in zip(report.SEEDS, match["rows"], strict=True):
                expected = np.flatnonzero(arrays[f"{seed}_{case}_column"])
                np.testing.assert_array_equal(row["episode"], expected)
                for field in visibility.FIELDS:
                    v = np.asarray(row[field])
                    assert (
                        len(v) == len(expected)
                        and min(v) >= 0
                        and max(v) <= 2_000
                        and np.all(v % 20 == 0)
                    )
                assert np.all(np.asarray(row["estimate"]) <= row["relative"])
            for field in visibility.FIELDS:
                np.testing.assert_array_equal(
                    match["stats"][field], visibility.bins(match["rows"], field)
                )


@pytest.mark.parametrize("name", ("full", "mabptt"))
def test_substep_contact_audit(name):
    raw = read(RESULTS / f"resolution-{name}.json")
    regular = read(RESULTS / f"{name}.json")
    stress = read(RESULTS / f"stress-{name}.json")
    for entry, row, faster in zip(raw["rows"], regular["rows"], stress["rows"], strict=True):
        assert entry["seed"] == row["seed"] == faster["seed"] and entry["step"] == row["step"]
        for key, v in entry["cases"].items():
            normal = faster["cases"]["fastest"] if key == "fastest" else row["suites"][key]
            assert v["standard"] == normal["success"]
            assert v["fine"] + len(set(v["extra"])) == v["standard"]
            assert sum(v["flags"]) >= len(v["extra"])
            assert all(0 <= i < raw["count"] for i in v["extra"])


def test_offline_viewer_contains_only_paired_trajectories():
    import base64

    from formation import explorer

    page = Path("docs/media/explorer.html").read_text()
    prefix, suffix = Path("formation/explorer.html").read_text().split("/*FLIGHT*/")
    assert page.startswith(prefix) and page.endswith(suffix)
    cases = json.loads(page[len(prefix) : -len(suffix)])
    for scene, key in zip(cases, explorer.SUITES, strict=True):
        suite, index, _ = video.CASES[key]
        assert scene["index"] == index
        for trial, method in zip(scene["methods"], explorer.LABELS, strict=True):
            seed = 0 if method in report.BASELINES else 31
            with np.load(RESULTS / f"{method}.npz", allow_pickle=False) as data:
                assert trial["success"] == data[f"{seed}_{suite}_success"][index]
            arr = np.frombuffer(base64.b64decode(trial["data"]), dtype="<i2").reshape(900, 25)
            assert (arr[-1, :9].reshape(3, 3)[:, 1] > 40 * 500).all()
            assert np.diff(arr[:, 20:24], axis=0).min() >= 0
            assert arr[trial["closest"], 17:20].min() == arr[:, 17:20].min()
