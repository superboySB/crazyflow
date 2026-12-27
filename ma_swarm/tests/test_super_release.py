"""Reconstruct the experiment tables from saved outcomes and original training events."""

import hashlib

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from ma_swarm import arena, evaluate, gradients, model, network, trials

ROOT = trials.ROOT


def test_histories_and_tensorboard():
    initial = []
    for name in (*trials.BASE, *arena.EXTENDED, *arena.PHASED, *arena.LONG_PHASED):
        run = ROOT / name
        cfg = evaluate.read(run / "config.json")
        history = evaluate.read(run / "history.json")
        assert tuple(cfg["seeds"]) == arena.SEEDS
        assert cfg["steps"] == (
            arena.LONG_STEPS if name in arena.EXTENDED + arena.LONG_PHASED else arena.STEPS
        )
        assert cfg["valid"] == 128 and cfg["batch"] == arena.BATCH
        assert cfg["checkpoints"] == arena.schedule(cfg["steps"])
        initial.append([r["reward"] for r in history if r["step"] == 0])
        for seed in arena.SEEDS:
            rows = [r for r in history if r["seed"] == seed]
            assert [r["step"] for r in rows] == cfg["checkpoints"]
            assert [r for r in rows if r["selected"]][-1] == evaluate.best(rows, seed)
            events = EventAccumulator(
                str(run / str(seed) / "tb"), size_guidance={"scalars": 0}
            ).Reload()
            for key in ("success", "reward", "elapsed_s"):
                entries = events.Scalars(key)
                assert [e.step for e in entries] == cfg["checkpoints"]
                np.testing.assert_allclose(
                    [e.value for e in entries], [r[key] for r in rows], rtol=1e-6
                )
            assert events.Scalars("train_return")[-1].step == cfg["steps"]
            if name == "supermimic":
                active = events.Scalars("actor_active")
                assert all(v.value == (v.step > arena.WARMUP) for v in active)
                assert network.load(run / str(seed) / "model.npz")[0][0].shape == (14, 64)
            if name.removeprefix("long_") in ("supermimic", "sm_frozen", "phase_value"):
                assert network.load(run / str(seed) / "critic.npz")[0][0].shape == (115, 64)
    for scores in initial[1:]:
        np.testing.assert_allclose(scores, initial[0], atol=0.001)


def test_model_data_per_seed():
    hashes = set()
    for seed in arena.SEEDS:
        path = ROOT / "models" / str(seed)
        cfg = evaluate.read(path / "metrics.json")
        assert cfg["agent_steps"] == 5120 * model.H and cfg["seed"] == seed + 100000
        assert cfg["best"] == min(
            cfg["history"], key=lambda r: sum(r[f"rmse_{i}"] for i in (1, 5, 15, 45))
        )
        hashes.add(hashlib.sha256((path / "best.npz").read_bytes()).hexdigest())
        events = EventAccumulator(str(path / "tb"), size_guidance={"scalars": 0}).Reload()
        assert events.Scalars("rmse_45")[-1].step == 4000
    assert len(hashes) == len(arena.SEEDS)


def test_budget_choices_and_actor_integrity():
    stats = evaluate.read(ROOT / "scores.json")
    spec = trials.design(ROOT)
    needed = set()
    for rule, methods in spec["groups"].items():
        assert set(stats["groups"][rule]) == set(methods)
        for name, entry in methods.items():
            saved = stats["groups"][rule][name]
            for field, v in entry.items():
                assert saved[field] == v
            if rule == "wall":
                assert entry["seconds"] <= spec["mappo_s"] + 1e-6
            if rule == "samples":
                assert entry["real"] + entry["imagined"] <= arena.STEPS * arena.BATCH * model.H * 4
            if rule == "data":
                assert entry["real"] <= spec["model_steps"]
            files = trials.weights(ROOT, spec, name, entry)
            assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] == saved["sha256"]
            needed.update(files)
    assert needed == set((ROOT / "budget").rglob("*.npz")) | {
        ROOT / m / str(seed) / "best.npz" for m in spec["groups"]["full"] for seed in arena.SEEDS
    }


def test_all_test_cases_and_pairing():
    stats = evaluate.read(ROOT / "scores.json")
    assert stats["key"] == trials.TEST and stats["n"] == 256
    with np.load(ROOT / "outcomes.npz", allow_pickle=False) as results:
        assert tuple(results["suites"]) == trials.SUITES
        assert tuple(results["seeds"]) == arena.SEEDS
        for rule, methods in stats["groups"].items():
            rows = stats["results"][rule]
            for m, item in methods.items():
                prefix = item["id"] + "__"
                data = {
                    k.removeprefix(prefix): results[k]
                    for k in results.files
                    if k.startswith(prefix)
                }
                assert data["success"].shape == (5, 3, 256)
                np.testing.assert_array_equal(data["success"], data["safe"] & data["reached"])
                np.testing.assert_array_equal(
                    data["safe"], ~(data["pair"] | data["bounds"] | data["obstacle"])
                )
                assert all(rows[m][k] == v for k, v in trials.summarize(data).items())
                if rule == "full":
                    idx = stats["sweep"].index(0.5)
                    np.testing.assert_array_equal(
                        stats["sweep_counts"][m][idx], data["success"][:, 2].sum(-1)
                    )
            assert trials.comparisons(rows) == stats["comparisons"][rule]


def test_replay_and_gradient_diagnostics():
    rows = evaluate.read(ROOT / "audit.json")["checks"]
    assert {r["method"] for r in rows} == set(
        (*trials.BASE, *arena.EXTENDED, *arena.PHASED, *arena.LONG_PHASED)
    )
    for row in rows:
        for check in ("history", "batch"):
            assert row[check + "_success"] <= 1 / 128 and row[check + "_reward"] <= 0.015
    report = evaluate.read(ROOT / "gradients.json")
    assert report["n"] == 64 and report["key"] == gradients.KEY and len(report["rows"]) == 10
    for r in report["rows"]:
        a = np.array(r["derivative"])
        b = np.array(r["finite_difference"])
        np.testing.assert_allclose(gradients.angle(a[None], b[None])[0], r["finite_cos"])
        for item in r["comparison"].values():
            c = np.array(item["cosines"])
            assert len(c) == report["n"] and np.abs(c).max() <= 1.000001
            np.testing.assert_allclose(c.mean(), item["mean"])


def test_offline_pairing_contains_all_reported_results():
    from ma_swarm import pairview

    template = (ROOT.parents[2] / "ma_swarm/pairview.html").read_text(encoding="utf-8")
    page = (ROOT.parent / "media/paired.html").read_text(encoding="utf-8")
    assert page == template.replace("__SNAPSHOT__", pairview.snapshot(ROOT))


def test_sensitivity_includes_every_seed_and_step():
    from ma_swarm import sensitivity

    data = evaluate.read(ROOT / "sensitivity.json")
    assert tuple(data["steps"]) == sensitivity.STEPS
    assert len(data["rows"]) == 20
    assert {(r["actor"], r["seed"], r["direction"]) for r in data["rows"]} == {
        (m, s, k)
        for m in ("sm_frozen", "supermimic")
        for s in arena.SEEDS
        for k in ("first", "all")
    }
    for r in data["rows"]:
        ref = np.asarray(r["reverse"])
        assert len(ref) == 64
        assert len(r["finite"]) == len(sensitivity.STEPS)
        for v in [r["forward"], *r["finite"]]:
            other = np.asarray(v["values"])
            cos = gradients.angle(ref[None], other[None])[0]
            np.testing.assert_allclose(v["cosine"], cos)
            np.testing.assert_allclose(
                v["relative_error"],
                np.linalg.norm(ref - other) / np.linalg.norm(ref),
                rtol=1e-5,
                atol=1e-8,
            )


def test_wind_failure_partition():
    data = evaluate.read(ROOT / "robustness.json")
    scores = evaluate.read(ROOT / "scores.json")
    assert data["seeds"] == scores["seeds"] and data["sweep"] == scores["sweep"]
    assert data["n"] == scores["n"]
    assert data["counts"].keys() == scores["sweep_counts"].keys()
    for name, rows in data["counts"].items():
        assert len(rows) == len(scores["sweep"])
        for row, expected in zip(rows, scores["sweep_counts"][name], strict=True):
            assert row["success"] == expected
            assert not any(row["delta"])
            assert np.isfinite(row["mean_error"]).all()
            counts = np.array([row[k] for k in ("success", "missed_only", "unsafe_only", "both")])
            assert np.min(counts) >= 0
            np.testing.assert_array_equal(counts.sum(0), data["n"])


def test_serial_cpu_evaluation_agrees_with_batched_gpu_results():
    data = evaluate.read(ROOT / "individual.json")
    assert data["backend"] == "cpu" and data["n"] == 256 and data["seed"] == arena.SEEDS[0]
    assert set(data["results"]) == set(trials.design(ROOT)["groups"]["full"])
    for row in data["results"].values():
        assert not any(row[k] for k in ("success", "pair", "obstacle", "bounds", "reached"))
        assert 0 <= row["mean_absolute"] <= row["max_absolute"] < 0.032
