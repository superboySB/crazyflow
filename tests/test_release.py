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


def test_both_training_stages():
    tracking = Path("release/tracking")
    guidance = Path("release/guidance")
    for run, tag, section, optimum in (
        (tracking, "val_loss", "training", min),
        (guidance, "val/score", "guidance", max),
    ):
        cfg = json.loads((run / "config.json").read_text())
        best = selected(run, tag, optimum, cfg[section]["updates"])
        with np.load(run / "best.npz") as model:
            assert int(model["step"]) == best.step
            np.testing.assert_allclose(model["result"], best.value, rtol=1e-6)
            assert all(np.isfinite(model[k]).all() for k in model.files if k.startswith("p"))
    with np.load(tracking / "best.npz") as actor, np.load(guidance / "best.npz") as team:
        for i in range(6):
            np.testing.assert_array_equal(actor[f"p{i}"], team[f"p{i}"])
