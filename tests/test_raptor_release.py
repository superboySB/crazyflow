"""Release integrity across checkpoint selection, flights, plots, events and firmware."""

import csv
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from raptor.cases import VIDEOS, plan
from raptor.charts import summarize
from raptor.media import load
from raptor.official.weights import tensor_digest
from raptor.suite import FAMILIES, SEEDS, labels, load_run, select

ROOT = Path("release")


def table(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def test_validation_recreates_selection(tmp_path):
    select(ROOT / "runs", tmp_path)
    assert (tmp_path / "selection.json").read_bytes() == (ROOT / "selection.json").read_bytes()
    report = json.loads((tmp_path / "selection.json").read_text())
    assert report["training_steps"] == 81788928000
    assert report["imitation_steps"] == 2516582400
    for name in [*FAMILIES, "selected"]:
        assert (tmp_path / f"{name}.npz").read_bytes() == (ROOT / f"{name}.npz").read_bytes()


def test_training_history_matches_events_and_budget():
    records = table(ROOT / "replicates.csv")
    assert [r["run"] for r in records] == labels()
    for row in records:
        label = row["run"]
        cfg, best, history = load_run(ROOT / "runs", label)
        assert int(row["seed"]) in SEEDS and cfg["seed"] == int(row["seed"])
        assert int(row["step"]) == best["step"]
        assert float(row["score"]) == best["score"]
        t = EventAccumulator(str(ROOT / "runs" / label), size_guidance={"scalars": 0}).Reload()
        events = t.Scalars("tracking/valid/score")
        assert events[-1].step == cfg["steps"] + cfg["imitate"]
        np.testing.assert_allclose(
            [e.value for e in events],
            [r["valid/score"] for r in history if "valid/score" in r],
            rtol=1.0e-6,
        )
        if cfg["imitate"]:
            assert t.Scalars("imitation/loss")[-1].step == cfg["imitate"]
        with np.load(ROOT / "runs" / label / "best.npz") as model:
            tensor_digest(model)


def test_paired_trials():
    rows = table(ROOT / "metrics.csv")
    info = json.loads((ROOT / "evaluation.json").read_text())
    expected = [case.name for case, _ in VIDEOS] + [case.name for case in plan()]
    assert len(set(expected)) == len(expected) == info["worlds_per_method"]
    assert len(rows) == 9 * len(expected)
    for name in info["models"]:
        trials = [r for r in rows if r["method"] == name]
        assert [r["name"] for r in trials] == expected
        assert [list(r.values())[1:21] for r in trials] == [
            list(r.values())[1:21] for r in rows[: len(expected)]
        ]
        for r in trials:
            if int(r["complete"]):
                axes = [float(r[axis + "_cm"]) for axis in "xyz"]
                np.testing.assert_allclose(float(r["rmse_cm"]), np.linalg.norm(axes))
                np.testing.assert_allclose(float(r["penalty_cm"]), float(r["rmse_cm"]))
            else:
                assert r["rmse_cm"] == "" and float(r["first_failure_s"]) <= 18
    for label, file in (
        ("RAPTOR", "official/raptor"),
        ("JAX BPTT", "selected"),
        ("Lag BPTT", "lag"),
    ):
        with np.load(ROOT / f"{file}.npz") as model:
            assert tensor_digest(model) == info["models"][label]


def test_traces_match_results_and_native_controller():
    rows = {(r["method"], r["name"]): r for r in table(ROOT / "metrics.csv")}
    records = load(ROOT / "traces.npz")
    assert len(records) == len(VIDEOS)
    for hist in records:
        assert hist.methods[:3] == ["RAPTOR", "CTBR", "JAX BPTT"]
        assert hist.start == 600 and hist.end == 1799
        assert not (np.diff(hist.valid.astype(int), axis=-1) > 0).any()
        values = hist.metrics()
        for i, method in enumerate(hist.methods):
            result = rows[method, hist.name]
            if int(result["complete"]):
                tv = np.mean([float(result[f"tv{k}_s"]) for k in range(1, 5)])
                np.testing.assert_allclose(
                    values[i, -1],
                    [float(result["rmse_cm"]), float(result["z_cm"]), tv],
                    atol=2e-5,
                    rtol=2e-5,
                )
        assert (ROOT / f"videos/{hist.name}.mp4").stat().st_size > 100000
    for idx, variant in [(0, "official"), (2, "trained")]:
        with np.load(ROOT / f"sitl/{variant}/trace.npz") as native:
            np.testing.assert_allclose(records[0].pos[idx], native["pos"], atol=5.0e-4, rtol=0)


def test_published_statistics(tmp_path):
    summarize(tmp_path, table(ROOT / "metrics.csv"))
    for file in ("summary.csv", "paired.csv"):
        assert (tmp_path / file).read_bytes() == (ROOT / "charts" / file).read_bytes()


def test_highrate_hold_and_command_limits():
    rows = table(ROOT / "highrate" / "flights.csv")
    assert len(rows) == 3120
    for method in ("RAPTOR", "JAX BPTT", "HF BPTT"):
        clean = [r for r in rows if r["method"] == method and r["group"] == "demo"]
        full = next(r for r in clean if int(r["hz"]) == 100)
        held = [float(r["rmse_cm"]) for r in clean if float(r["alpha"]) == 0]
        assert len(held) == 3
        np.testing.assert_allclose(held, float(full["rmse_cm"]), atol=0.003)
    records = table(ROOT / "metrics.csv")
    native = table(ROOT / "native-ctbr.csv")
    reference = [r for r in records if r["method"] in ("CTBR", "CTBR tuned")]
    assert len(reference) == len(native) > 0
    for base, extra in zip(reference, native, strict=True):
        assert (base["name"], base["method"]) == (extra["name"], extra["method"])
        delay = float(base["first_missing_sample_s"]) - float(base["first_failure_s"])
        assert -1.0e-8 <= delay <= 0.009501


def test_hf_post_training():
    folder = ROOT / "stability"
    selected = json.loads((folder / "selection.json").read_text())
    for seed in SEEDS:
        path = folder / f"hf-{seed}"
        cfg = json.loads((path / "config.json").read_text())
        assert cfg["steps"] * cfg["envs"] * cfg["horizon"] == 314572800
        ev = EventAccumulator(str(path)).Reload().Scalars("valid/score")
        assert ev[-1].step == 1536
        np.testing.assert_allclose(
            min(e.value for e in ev), selected["scores"][path.name], rtol=1e-6
        )
    winner = min(selected["scores"], key=selected["scores"].get)
    assert winner == selected["chosen"]
    assert (folder / "actor.npz").read_bytes() == (folder / winner / "best.npz").read_bytes()


def test_seed_report_uses_identical_flights_to_full_batch():
    winners = json.loads((ROOT / "selection.json").read_text())["winners"]
    replicates = {r["run"]: r for r in table(ROOT / "replicates.csv")}
    summary = table(ROOT / "charts/summary.csv")
    names = {
        "selected": "JAX BPTT",
        "finetune": "Fine-tune",
        "lag": "Lag BPTT",
        "rate": "Rate BPTT",
        "fresh": "Distill",
    }
    for key, name in names.items():
        subset = replicates[winners[key]["run"]]
        for group in ("stress", "mixed", "route", "grid"):
            row = next(
                r
                for r in summary
                if r["method"] == name and r["hz"] == "100" and r["group"] == group
            )
            assert subset[group + "_completed"] == row["completed"]
            np.testing.assert_allclose(
                float(subset[group + "_cm"]), float(row["avg_cost_cm"]), rtol=1e-7
            )
