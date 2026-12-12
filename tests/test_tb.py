"""Check JAX training events through the official TensorBoard scalar reader."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from zuanfeng.tb import export, log_record


def _reader(path: Path) -> Any:
    module = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    return module.EventAccumulator(str(path)).Reload()


def test_inline_events_and_reload(tmp_path: Path) -> None:
    config = {"method": "bptt"}
    log_record(tmp_path, {"step": 0, "seconds": 4.2, "success": 0.125, "update": []}, config)
    reader = _reader(tmp_path / "tensorboard")
    assert reader.Scalars("validation/success")[0].value == 0.125
    log_record(
        tmp_path,
        {
            "step": 2800,
            "success": 0.99,
            "narrow": 0.90625,
            "combined": 0.75,
            "seconds": 30.1,
            "samples": 14000,
            "update": [1.5, 0.03],
        },
        config,
    )
    reader.Reload()
    assert [v.step for v in reader.Scalars("validation/success")] == [0, 2800]
    assert reader.Scalars("validation/narrow")[0].value == 0.90625
    assert reader.Scalars("train/gradient_norm")[0].value == pytest.approx(0.03)
    assert reader.Scalars("train/objective")[0].value == 1.5
    assert reader.Scalars("progress/samples")[0].value == 14000


def test_export_raw_uses_paired_checkpoint(tmp_path: Path) -> None:
    source = tmp_path / "runs"
    for name in ("rgb", "state"):
        run = source / name
        run.mkdir(parents=True)
        (run / "config.json").write_text('{"method":"ppo"}')
        (run / "curve.jsonl").write_text(
            '{"step":0,"success":0.5}\n{"step":5,"success":1,"update":[1,2,3]}\n'
            '{"step":10,"success":0.9}\n{"step":'
        )
        (run / "best.npz").write_bytes(name.encode())
        (run / "best.json").write_text('{"step":5}')
    summary = tmp_path / "summary.json"
    summary.write_text(
        json.dumps(
            [
                {
                    "name": "rgb",
                    "suite": "narrow",
                    "success_rate": 0.875,
                    "sha256": hashlib.sha256(b"rgb").hexdigest(),
                }
            ]
        )
    )
    out = tmp_path / "tb"
    for _ in range(2):
        assert export([source], out, summary) == 2
    reader = _reader(out / "rgb")
    assert len(reader.Scalars("validation/success")) == 3
    assert reader.Scalars("train/mean_reward")[0].value == 3
    (scalar,) = reader.Scalars("test/narrow/success_rate")
    assert scalar.value == 0.875 and scalar.step == 5
    (source / "rgb/best.npz").write_bytes(b"other")
    with pytest.raises(ValueError, match="Mismatched checkpoint"):
        export([source], out, summary)


def test_archived_runs_match_evaluation(tmp_path: Path) -> None:
    data = Path("docs/results")
    assert export([data / "training.json"], tmp_path, data / "summary.json") == 20
    original = json.loads((data / "training.json").read_text())
    for name, run in original.items():
        reader = _reader(tmp_path / name)
        actual = reader.Scalars("validation/success")
        assert [pt.step for pt in actual] == [r["step"] for r in run["curve"]]
        assert [pt.value for pt in actual] == pytest.approx([r["success"] for r in run["curve"]])
        assert reader.Scalars("test/standard/success_rate")[0].step == run["step"]
