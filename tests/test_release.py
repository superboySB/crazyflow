"""Cross-check the shipped checkpoint against validation events from the full run."""

import hashlib
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def selected(run, tag, optimum, last_step):
    events = EventAccumulator(str(run / "tensorboard"), size_guidance={"scalars": 0}).Reload()
    for name in events.Tags()["scalars"]:
        series = events.Scalars(name)
        assert all(np.isfinite(x.value) for x in series), name
        steps = [x.step for x in series]
        assert steps == sorted(set(steps)), name
    validation = events.Scalars(tag)
    assert validation[-1].step == last_step
    result = optimum(validation, key=lambda x: x.value)
    print(tag, "best", result.step, "/", last_step, result.value)
    return result


def test_selection_and_strategy():
    run = Path("release")
    cfg = json.loads((run / "config.json").read_text())
    info = json.loads((run / "selection.json").read_text())
    best = selected(run, "validation/loss", min, cfg["iterations"])
    assert info["step"] == best.step
    np.testing.assert_allclose(info["loss"], best.value, rtol=1e-6)
    strategy = json.loads((run / "strategy.json").read_text())
    assert hashlib.sha256((run / "best.npz").read_bytes()).hexdigest() == strategy["sha256"]
    with np.load(run / "best.npz") as model:
        assert all(np.isfinite(model[name]).all() for name in model.files)
    np.testing.assert_allclose(np.sum(strategy["mixture"]), 1.0, atol=1e-6)
    assert np.min(strategy["mixture"]) >= 0.0
