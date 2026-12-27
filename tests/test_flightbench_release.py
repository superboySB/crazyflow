"""Audit every released checkpoint, training curve and paired test statistic."""

import json
from pathlib import Path

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from flightbench import evaluate, maps, net, plant, stress, train

ROOT = Path("release")
SEEDS = [11, 29, 47]
PPO = ["route", "robust", "depth", "small", "transfer", "vision_rl", "imu_rl"]
STUDENTS = ["vision", "imu"]
FIXED = ["fixed3", "fixed5", "bend", "fast", "mpc"]


def read(path):
    return json.loads(path.read_text())


@pytest.mark.parametrize("name", PPO + STUDENTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_selection_from_tensorboard(name, seed):
    base = ROOT / name / str(seed)
    cfg = read(base / "config.json")
    selection = read(base / "selection.json")
    log = EventAccumulator(str(base / "tensorboard"), size_guidance={"scalars": 0}).Reload()
    scores = log.Scalars("validation/quality")
    expected = [h["step"] for h in selection["history"]]
    assert [m.step for m in scores] == expected
    assert cfg["validation_key"] == train.VAL_KEY and cfg["seed"] == seed
    assert cfg["seeds"] == SEEDS and cfg["validation_size"] == 512
    assert expected[-1] == cfg["iterations"] == (1200 if name in PPO else 500)
    assert max(scores, key=lambda m: m.value).step == selection["best"]["step"]
    np.testing.assert_allclose(
        [m.value for m in scores], [h["quality"] for h in selection["history"]]
    )
    params, mode, tables, step = net.load(base / "best.npz")
    assert (mode, step) == (cfg["mode"], selection["best"]["step"])
    assert tables == plant.tables()
    assert all(np.isfinite(arr).all() for layer in params for arr in layer)
    key = "train/samples" if name in PPO else "train/labels"
    n = cfg["envs"] * cfg["horizon"] * cfg.get("chunks", 1)
    assert n == (262144 if name in PPO else 131072)
    assert log.Scalars(key)[-1].value == n * expected[-1]
    if name in STUDENTS:
        bc = max((x for x in scores if x.step <= cfg["bc"]), key=lambda x: x.value)
        assert bc.step == selection["bc"]["step"] == net.load(base / "bc.npz")[-1]
        assert cfg["teacher_step"] == net.load(ROOT / "robust" / str(seed) / "best.npz")[-1]
    if name.endswith("_rl"):
        prior = ROOT / name.removesuffix("_rl") / str(seed) / "best.npz"
        weights, _, _, prior_step = net.load(prior)
        assert cfg["prior_step"] == prior_step and len(params) == 7
        for actual, source in zip(params[:4], weights, strict=True):
            for a, b in zip(actual, source, strict=True):
                np.testing.assert_array_equal(a, b)
    if name == "transfer":
        assert cfg["cases"] == [maps.NAMES[i] for i in train.TRANSFER_CASES]
        assert set(k[6:] for k in log.Tags()["scalars"] if k.startswith("cases/")) == set(
            cfg["cases"]
        )


def test_all_outcomes_recompute_published_rates():
    meta = read(ROOT / "test/scores.json")
    assert meta["test_key"] == evaluate.TEST_KEY
    assert len({meta["test_key"], train.VAL_KEY, stress.KEY}) == 3
    counts = meta["counts"]
    assert counts == {"nominal": 1, "launch": 10, "gust": 64, "storm": 64}
    learned = PPO + STUDENTS + ["bc_vision", "bc_imu"]
    tags = FIXED + [f"{k}_{s}" for k in learned for s in SEEDS]
    assert set(tags) == set(meta["results"]) == set(meta["policy"])
    with np.load(ROOT / "test/outcomes.npz", allow_pickle=False) as a:
        for tag in tags:
            success = a[tag + "__success"]
            assert success.shape == (139, 8)
            assert not ((a[tag + "__hit"] | a[tag + "__bounds"]) & success).any()
            assert np.all(success == (a[tag + "__passed"] == [1, 1, 1, 1, 1, 2, 2, 4]))
            if tag not in FIXED:
                kind, seed = tag.rsplit("_", 1)
                path = ROOT / kind.removeprefix("bc_") / seed
                key = "bc" if kind.startswith("bc_") else "best"
                assert meta["policy"][tag]["step"] == read(path / "selection.json")[key]["step"]
            row = 0
            for group, n in counts.items():
                stats = meta["results"][tag][group]
                block = success[row : row + n]
                assert stats["total"]["success"] == block.mean()
                assert [stats["cases"][k]["success"] for k in maps.NAMES] == block.mean(0).tolist()
                row += n


def test_independent_wind_and_scale():
    meta = read(ROOT / "stress/stress.json")
    assert meta["test_key"] == stress.KEY and meta["levels"] == list(stress.LEVELS)
    with np.load(ROOT / "stress/stress.npz", allow_pickle=False) as a:
        for tag, stats in meta["results"].items():
            flights = a[tag + "__success"]
            assert flights.shape == (len(stress.LEVELS), 32, 8)
            assert flights.mean((1, 2)).tolist() == stats["success"]
    runs = read(ROOT / "scale.json")["results"]
    assert [r["worlds"] for r in runs] == [128, 512, 2048, 4096, 8192, 16384, 32768]
    for r in runs:
        assert len(r["seconds"]) == 20
        assert r["hz500_steps_s"] == pytest.approx(r["batch"] * 40 / np.median(r["seconds"]))


def test_reference_parser():
    from flightbench import parity

    report = read(ROOT / "parity.json")
    assert report["sha256"] == parity.SHA and report["test_key"] == evaluate.TEST_KEY
    assert report["step"] == net.load(ROOT / "route/11/best.npz")[-1]
    for method in ("route", "fixed5"):
        result = report[method]
        assert result["trials"] == 32 and result["finish_mismatches"] == 0
        assert all(x["collinear"] > 0 for x in result["upstream_undefined_curvature"])
        assert max(result["max_abs_error"].values()) < 1.0e-5


def test_shift_profiles():
    from flightbench import shifts

    data = read(ROOT / "shifts/scores.json")
    assert data["test_key"] == shifts.KEY
    assert shifts.KEY not in (evaluate.TEST_KEY, train.VAL_KEY, stress.KEY)
    assert data["counts"] == dict.fromkeys(shifts.PROFILES, 32)
    with np.load(ROOT / "shifts/outcomes.npz", allow_pickle=False) as a:
        for tag, row in data["results"].items():
            measured = a[tag + "__success"].reshape(len(shifts.PROFILES), 32, 8).mean((1, 2))
            assert measured.tolist() == [row[k]["success"] for k in shifts.PROFILES]


def test_validation_recheck_matches_saved_reference():
    for device in ("cpu", "gpu"):
        replay = read(ROOT / f"recheck-{device}.json")
        assert len(replay["results"]) == 33
        for tag, row in replay["results"].items():
            name, seed, variant = tag.rsplit("_", 2)
            source = read(ROOT / name / seed / "selection.json")[variant]
            assert row["step"] == source["step"]
            assert row["stored"] == source["quality"]
            assert row["stored_successes"] == round(512 * source["success"])
            assert row["successes"] == round(512 * np.mean(row["cases"]))
            assert row["quality_delta"] == pytest.approx(row["quality"] - row["stored"])
            if device == "gpu":
                assert row["successes"] == row["stored_successes"]
                assert row["quality_delta"] == 0
            elif variant == "best":
                assert row["successes"] == row["stored_successes"]
                assert abs(row["quality_delta"]) < 0.000672


def test_speed_cap_reuses_transfer_weights_and_metrics_are_conditional():
    from flightbench import shifts

    guard = read(ROOT / "guard/scores.json")
    assert guard["test_key"] == evaluate.GUARD_KEY
    assert evaluate.GUARD_KEY not in (evaluate.TEST_KEY, stress.KEY, shifts.KEY, train.VAL_KEY)
    for s in SEEDS:
        for tag in evaluate.GUARDS:
            assert guard["policy"][f"{tag}_{s}"]["step"] == guard["policy"][f"transfer_{s}"]["step"]
    for group in ("test", "guard", "shifts"):
        with np.load(ROOT / group / "outcomes.npz", allow_pickle=False) as a:
            for field in a.files:
                if not field.endswith("__benchmark"):
                    continue
                tag = field.removesuffix("__benchmark")
                ok = a[field]
                for key in ("length", "speed", "acc", "jerk", "curvature"):
                    values = a[f"{tag}__{key}"]
                    np.testing.assert_array_equal(np.isfinite(values), ok)
                    assert np.isnan(values[~ok]).all() and (values[ok] >= 0).all()
