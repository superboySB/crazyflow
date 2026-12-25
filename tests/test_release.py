"""Check published results using only this checkout and the CPU image."""

import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from cinema import amp, benchmark, evaluate, policy
from cinema import physics as ph

ASSETS = Path("assets")


def test_published_episode_counts_and_summary(tmp_path):
    results = ASSETS / "results"
    benchmark.summarize(tmp_path, source=results / "episodes.csv")
    assert (tmp_path / "summary.csv").read_bytes() == (results / "summary.csv").read_bytes()


def test_weight_bindings_and_training_records():
    frozen = json.loads((ASSETS / "results/frozen.json").read_text())
    assert frozen["physics"] == evaluate.digest(ph.PARAM_FILE)
    assert frozen["selected"] == benchmark.SELECTED
    root = ASSETS / "models"
    assert len(frozen["checkpoints"]) == 21
    for name, expected in frozen["checkpoints"].items():
        path = root / name
        assert evaluate.digest(path) == expected
        if path.name == "loops.npz":
            continue
        run = path.parent
        cfg = json.loads((run / "config.json").read_text())
        if path.name == "actor.npz":
            policy.load(path)
            with np.load(path) as data:
                assert int(data["meta_step"]) == cfg["steps"]
        else:
            amp.load(path, cfg["style"], root / "base61/actor.npz")
            with np.load(path) as data:
                assert all(np.isfinite(data[k]).all() for k in data if k.startswith("d_"))
        trace = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        assert trace[-1]["step"] == cfg["steps"]
        assert trace[-1]["samples"] == cfg["batch"] * cfg["horizon"] * cfg["steps"]
        tb = EventAccumulator(str(run / "tensorboard")).Reload()
        for idx, key in enumerate(cfg["update_names"]):
            events = tb.Scalars("train/" + key)
            records = [r for r in trace if r["update"]]
            assert [e.step for e in events] == [r["step"] for r in records]
            np.testing.assert_allclose(
                [e.value for e in events], [r["update"][idx] for r in records]
            )
