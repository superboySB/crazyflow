"""Cross-check the shipped checkpoint against validation events from the full run."""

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


def test_validation_and_frozen_model():
    run = Path("release")
    cfg = json.loads((run / "config.json").read_text())
    info = json.loads((run / "selection.json").read_text())["best"]
    best = selected(run, "validation/quality", max, cfg["iterations"])
    assert info["step"] == best.step
    np.testing.assert_allclose(info["quality"], best.value, rtol=1e-6)
    with np.load(run / "best.npz") as model:
        assert int(model["step"]) == best.step
        assert json.loads(model["model"].item()) == cfg["model"]
        assert all(np.isfinite(model[k]).all() for k in model.files if k.startswith("layer_"))


def test_full_episode_tuning():
    run = Path("release/tune")
    cfg = json.loads((run / "config.json").read_text())
    info = json.loads((run / "selection.json").read_text())["best"]
    best = selected(run, "validation/quality", max, cfg["iterations"])
    assert info["step"] == best.step
    np.testing.assert_allclose(info["quality"], best.value, rtol=1e-6)
    with np.load(run / "best.npz") as tuned, np.load(run.parent / "best.npz") as base:
        assert int(base["step"]) == cfg["source_update"]
        assert int(tuned["step"]) == best.step
        for key in base.files:
            if key not in {"step", "layer_2_bias"}:
                np.testing.assert_array_equal(tuned[key], base[key])
        assert np.isfinite(tuned["layer_2_bias"]).all()
