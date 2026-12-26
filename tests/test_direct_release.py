"""Published weights, development/test separation, logs and episode-level statistics."""

import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from cinema import direct, direct_eval, direct_suite, retrain
from cinema import physics as ph

ROOT = direct_suite.ROOT
RESULTS = Path("assets/benchmark")


def test_frozen_direct_experiments(tmp_path):
    protocol = json.loads((ROOT / "protocol.json").read_text())
    assert protocol["physics"] == direct_eval.digest(ph.PARAM_FILE)
    published = {str(p.relative_to(ROOT)) for p in ROOT.rglob("*.npz")}
    assert set(protocol["weights"]) == published
    for name, sha in protocol["weights"].items():
        assert direct_eval.digest(ROOT / name) == sha
    runs = sorted(f.parent for f in ROOT.glob("*/config.json"))
    assert {f.parent for f in ROOT.glob("*/actor.npz")} == set(runs)
    referenced = {
        name.split("/")[0]
        for split in ("map", "style", "cut", "transfer", "adapt")
        for name in protocol[split]
    }
    assert {r.name for r in runs} == referenced
    for frozen in (False, True):
        commands = retrain.plan(runs, tmp_path / "refit", frozen_parents=frozen)
        assert len(commands) == len(runs)
    for r in runs:
        cfg = json.loads((r / "config.json").read_text())
        _, mode, style = direct.load(r / "actor.npz")
        assert mode == cfg["mode"] and style == cfg.get("style", "track")
        with np.load(r / "actor.npz") as d:
            assert int(d["step"]) == cfg["steps"]
        if "std" in cfg and style != "track":
            with np.load(r / "critic.npz") as d:
                assert all(np.isfinite(d[k]).all() for k in d)
                assert d["w0"].shape == (48, 1024) and d["w1"].shape == (1024, 512)
        trace = [json.loads(s) for s in (r / "metrics.jsonl").read_text().splitlines()]
        assert trace[-1]["step"] == cfg["steps"]
        assert trace[-1]["samples"] == cfg["steps"] * cfg["batch"] * cfg["horizon"]
        tb = EventAccumulator(str(r / "tensorboard")).Reload()
        for i, k in enumerate(cfg["update_names"]):
            samples = tb.Scalars("train/" + k)
            assert [s.step for s in samples] == [x["step"] for x in trace]
            np.testing.assert_allclose([s.value for s in samples], [x["update"][i] for x in trace])


def test_report_and_paired_episodes(tmp_path):
    protocol = json.loads((ROOT / "protocol.json").read_text())
    rows = direct_suite.read(RESULTS / "episodes.csv")
    direct_suite.tables(rows, tmp_path)
    for f in ("summary.csv", "pooled.csv"):
        assert (tmp_path / f).read_bytes() == (RESULTS / f).read_bytes()
    dev = direct_suite.read(RESULTS / "development.csv")
    dev_summary = direct_suite.aggregate(dev)
    assert len(dev_summary) == len(protocol["dev"]) * 6
    assert {r["seed"] for r in dev} == {direct_suite.DEV}
    assert {r["seed"] for r in rows} == set(direct_suite.TEST + direct_suite.ADAPT)
    assert not ({r["seed"] for r in dev} & {r["seed"] for r in rows})
    groups = direct_suite.aggregate(rows)
    assert all(r["episodes"] == 64 for r in groups)
    expected = sum(
        len(protocol[split])
        * len(list(direct_suite.plan(split, None)))
        * (3 if split == "map" else 1)
        for split in ("map", "style", "cut", "transfer", "adapt")
    )
    assert len(groups) == expected
    for r in rows:
        assert r["valid"] <= r["planned"]
        assert r["complete"] + r["contact"] == 1
        assert r["failure"] <= r["failure_sum"]
        assert r["geometry_success"] == int(r["complete"] and r["geometry"])


def test_supplementary_gallery_is_self_contained():
    page = Path("reports/direct.html").read_text()
    assert "/*__REPLAY__*/" not in page
    assert "trust-corkscrew" in page and "ppo-local" in page
    for name in ("styles", "pillars", "fast", "limits", "transfer", "ablation", "surge"):
        for ext in ("mp4", "gif"):
            assert (Path("assets/media") / f"{name}.{ext}").stat().st_size > 10000
