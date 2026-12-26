"""Verify the published selection and timing records against the original events."""

from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ma_swarm import evaluate, network, train

ROOT = Path("docs/ma_swarm/release")


def test_model_selection():
    directory = ROOT / "model"
    meta = evaluate.read(directory / "metrics.json")
    best = min(
        meta["history"], key=lambda row: sum(v for k, v in row.items() if k.startswith("rmse_"))
    )
    assert best == meta["best"]
    with np.load(directory / "best.npz") as data:
        assert data["w0"].shape == (14, 64)
        assert data["w2"].shape == (64, 12)
    events = EventAccumulator(str(directory / "tb"), size_guidance={"scalars": 0}).Reload()
    choices = events.Scalars("rmse_45")
    assert choices[-1].step == meta["steps"]
    np.testing.assert_allclose(
        [x.value for x in choices], [row["rmse_45"] for row in meta["history"]]
    )


def test_seeds_and_selected_checkpoints():
    histories = evaluate.records(ROOT)
    scores = evaluate.read(ROOT / "scores.json")
    assert scores["seeds"] == list(train.SEEDS)
    starts = []
    for name, rows in histories.items():
        cfg = evaluate.read(ROOT / name / "config.json")
        assert cfg["steps"] == 800 and cfg["batch"] == 128 and cfg["valid"] == 128
        assert cfg["seeds"] == scores["seeds"]
        starts.append([r["reward"] for r in rows if r["step"] == 0])
        for seed in train.SEEDS:
            record = [r for r in rows if r["seed"] == seed]
            selected = [r for r in record if r["selected"]][-1]
            assert selected == evaluate.best(rows, seed)
            event_dir = ROOT / name / str(seed) / "tb"
            events = EventAccumulator(str(event_dir), size_guidance={"scalars": 0}).Reload()
            for field in ("reward", "success", "elapsed_s"):
                pairs = events.Scalars(field)
                assert [e.step for e in pairs] == [x["step"] for x in record]
                np.testing.assert_allclose(
                    [e.value for e in pairs], [x[field] for x in record], rtol=1.0e-6
                )
            assert events.Scalars("train_return")[-1].step == cfg["steps"]
            net = network.load(event_dir.parent / "best.npz")
            assert [w.shape for w, _ in net] == [(14, 32), (32, 32), (32, 2)]
            assert all(np.isfinite(x).all() for layer in net for x in layer)
    np.testing.assert_allclose(starts[0], starts[1], rtol=1.0e-5)
    np.testing.assert_allclose(starts[0], starts[2], rtol=1.0e-5)
    assert evaluate.budgets(ROOT, scores["seeds"])["validation"] == scores["validation"]


def test_randomized_test_denominators():
    scores = evaluate.read(ROOT / "scores.json")
    n = scores["per_suite"]
    assert n == 256
    for method in evaluate.METHODS:
        rows = scores["results"][method]
        assert [x["seed"] for x in rows] == list(train.SEEDS)
        for item in rows:
            assert item["nominal"]["success"] in [0, 1]
            total = 0
            for suite in evaluate.SUITES[1:]:
                row = item[suite]
                assert 0 <= row["success"] <= min(row["safe"], row["reached"]) <= n
                total += row["success"]
            assert item["rate"] == total / (3 * n)
    for reference, result in scores["paired"].items():
        for field, t in result.items():

            def rates(m):
                return [row[field] for row in scores["results"][m]]

            assert evaluate.paired(rates("mabptt"), rates(reference)) == t


def test_time_trial():
    saved = evaluate.read(ROOT / "scores.json")
    extra = saved["time_trial"]
    comparisons = [
        ("mappo", "mappo_selected", 520),
        ("mabptt_time", "mabptt_selected", extra["mabptt_last"]),
    ]
    for method, field, step in comparisons:
        hist = evaluate.read(ROOT / method / "history.json")
        eligible = [row for row in hist if row["step"] <= step]
        assert [evaluate.best(eligible, seed)["step"] for seed in train.SEEDS] == extra[field]
        for seed in train.SEEDS:
            events = EventAccumulator(
                str(ROOT / method / str(seed) / "tb"), size_guidance={"scalars": 0}
            ).Reload()
            rows = [r for r in hist if r["seed"] == seed]
            np.testing.assert_allclose(
                [v.value for v in events.Scalars("reward")], [row["reward"] for row in rows]
            )
    assert extra["mabptt_seconds"] <= saved["total_seconds"]["mappo"]
    assert extra["paired"]["rate"] == evaluate.paired(
        [r["rate"] for r in saved["results"]["mabptt_time"]],
        [r["rate"] for r in saved["results"]["mappo_520"]],
    )


def test_extended_world_model_experiment():
    saved = evaluate.read(ROOT / "scores.json")
    extra, control = saved["time_trial"], saved["wm_trial"]
    assert extra["mabptt_last"] == control["last"] == 26000
    trials = ("mabptt_time", "mappo_wm_long")
    runs = [evaluate.read(ROOT / method / "config.json") for method in trials]
    expected = evaluate.read(ROOT / "mappo_wm" / "config.json")
    for cfg in runs:
        assert cfg["steps"] == 26000 and cfg["interval"] == 1300
        for key in ("valid", "valid_key", "batch", "seeds", "model_s"):
            assert cfg[key] == expected[key]
    history = [evaluate.read(ROOT / name / "history.json") for name in trials]
    for seed in train.SEEDS:
        steps = [[r["step"] for r in log if r["seed"] == seed] for log in history]
        assert len(steps[0]) == 23 and steps[0] == steps[1]
        folder = ROOT / trials[1] / str(seed)
        events = EventAccumulator(str(folder / "tb"), size_guidance={"scalars": 0}).Reload()
        assert [e.step for e in events.Scalars("success")] == steps[1]
        assert events.Scalars("train_return")[-1].step == control["last"]
        assert network.load(folder / "best.npz")[0][0].shape == (14, 32)
    assert control["selected"] == [evaluate.best(history[1], seed)["step"] for seed in train.SEEDS]
    for name, other in [("vs_mappo_full", "mappo"), ("vs_wm_trial", "mappo_wm_long")]:
        for field in ("rate", "mean_return"):
            assert extra[name][field] == evaluate.paired(
                [r[field] for r in saved["results"]["mabptt_time"]],
                [r[field] for r in saved["results"][other]],
            )


def test_episode_outcomes():
    saved = evaluate.read(ROOT / "scores.json")
    with np.load(ROOT / "outcomes.npz", allow_pickle=False) as data:
        assert tuple(data["suites"]) == evaluate.SUITES[1:]
        assert tuple(data["seeds"]) == train.SEEDS
        assert set(data["methods"]) == set(saved["results"])
        assert data["success"].shape == (6, 5, 3, 256)
        np.testing.assert_array_equal(data["success"], data["safe"] & data["reached"])
        np.testing.assert_array_equal(
            data["safe"], ~(data["pair"] | data["obstacle"] | data["bounds"])
        )
        for key in ("success", "safe", "reached", "pair", "obstacle", "bounds"):
            expected = [
                [[row[suite][key] for suite in data["suites"]] for row in saved["results"][method]]
                for method in data["methods"]
            ]
            np.testing.assert_array_equal(data[key].sum(axis=-1), expected)
