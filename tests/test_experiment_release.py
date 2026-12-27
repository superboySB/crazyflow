"""Recompute all published test rows, deployment probes and selection decisions."""

import csv
import json
from pathlib import Path

import numpy as np

from experiment.parity import compare
from experiment.report import rows

ROOT = Path("release")


def test_results():
    with (ROOT / "summary.csv").open() as f:
        report = list(csv.DictReader(f))
    assert len(report) == 28
    for actual, row in zip(rows(ROOT / "trials"), report, strict=True):
        assert actual.keys() == row.keys()
        for key, value in actual.items():
            if key == "policy":
                assert row[key] == value
            else:
                assert np.isclose(float(row[key]), value, atol=1e-5)


def test_action_probes():
    for name in ("orig", "fast", "wide", "design2048", "design4096"):
        path = ROOT / "trials" / (name + "-1.4") / "probe.npz"
        params = ROOT / "models" / name / "best.json" if name.startswith("design") else None
        result = compare(path, params)
        assert result["rows"] == 3072
        assert result["maximum"] < 0.0001


def test_training_records():
    checkpoints = []
    for fname in ("selection.csv", "wide.csv"):
        with (ROOT / fname).open() as f:
            checkpoints.extend(list(csv.DictReader(f)))
    for recipe, n in (("orig", 2), ("fast", 8), ("wide", 8)):
        candidates = [r for r in checkpoints if r["recipe"] == recipe]
        assert len(candidates) == n
        assert all(
            r["seed"] == r["reset_seed"] == "42910" and r["envs"] == "256" for r in candidates
        )
        best = max(candidates, key=lambda r: float(r["reward"]))
        assert [r for r in candidates if r["selected"] == "1"] == [best]
        assert (ROOT / "models" / (recipe + ".pt")).stat().st_size > 0
        assert list((ROOT / "logs" / recipe).glob("events.out.tfevents.*"))
    for envs in (2048, 4096):
        for seed in (43, 17, 89):
            src = ROOT / "models" / (f"design{envs}" + (f"-s{seed}" if seed != 43 else ""))
            config = json.loads((src / "config.json").read_text())
            assert config["seed"] == seed
            assert config["envs"] == envs
            assert config["envs"] * config["generations"] * config["horizon"] == 78643200
            scores = [json.loads(r) for r in (src / "scores.jsonl").read_text().splitlines()]
            assert len(scores) == config["generations"]
            best = max((r for r in scores if "valid_return" in r), key=lambda r: r["valid_return"])
            params = json.loads((src / "best.json").read_text())
            assert best["generation"] == params["generation"]
            np.testing.assert_array_equal(best["parameters"], params["parameters"])
            assert list(src.glob("events.out.tfevents.*"))


def test_stress_matches_archive():
    from experiment.stress import results

    rows = list(results(ROOT / "stress.npz"))
    assert len(rows) == 21
    with (ROOT / "stress.csv").open() as fp:
        assert list(csv.DictReader(fp)) == [{k: str(v) for k, v in row.items()} for row in rows]
    with (
        np.load(ROOT / "trials/geometric-1.4/trials.npz") as primary,
        np.load(ROOT / "stress.npz") as stress,
    ):
        assert not np.array_equal(primary["goal"], stress["goal"])


def test_seed_ranges():
    from experiment.comparison import calculate

    data = list(calculate(ROOT / "summary.csv"))
    assert len(data) == 16
    with (ROOT / "comparison.csv").open() as file:
        for expected, actual in zip(data, csv.DictReader(file), strict=True):
            assert expected["policy"] == actual["policy"]
            for field, value in expected.items():
                if field != "policy":
                    assert np.isclose(float(actual[field]), value)


def test_trim_policy_and_test_records(tmp_path):
    from experiment.integral import evaluate
    from experiment.precision import check

    folder = ROOT / "integral"
    candidates = list(csv.DictReader((folder / "gains.csv").open()))
    assert len(candidates) == 5
    best = max(candidates, key=lambda r: (int(r["strict"]), int(r["success"]), float(r["reward"])))
    params = json.loads((ROOT / "models" / "trimmed.json").read_text())
    assert params.pop("integral_gain") == float(best["gain"])
    assert params == json.loads((ROOT / "models" / "design4096" / "best.json").read_text())
    assert all(r["seed"] == "70773" for r in candidates)
    file = tmp_path / "integral.csv"
    evaluate(folder, file)
    assert file.read_text() == (folder / "comparison.csv").read_text()
    for p in folder.glob("extra-*/trials.npz"):
        check(p)
