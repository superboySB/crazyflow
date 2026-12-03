"""Event-level policy-axis conversion, source preservation and fail-closed units."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from scripts import compare_training as comparison

if TYPE_CHECKING:
    from pathlib import Path


def write_events(directory: Path, *, step: int = 245760, unit: str | None = None) -> Path:
    """Write real scalar/text TFRecords without a TensorFlow or Torch writer."""
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.summary.writer.record_writer import RecordWriter

    directory.mkdir()
    path = directory / "events.out.tfevents.test"
    with path.open("wb") as stream:
        writer = RecordWriter(stream)
        writer.write(Event(file_version="brain.Event:2").SerializeToString())
        if unit == "environment_transitions":
            text = "Scalar Step is total environment transitions. Original source metadata."
            for tag, body in (
                ("Run/metric_semantics/text_summary", text),
                ("Run/config/text_summary", '```json\n{"num_envs": 2048}\n```'),
            ):
                writer.write(
                    Event(
                        summary=Summary(
                            value=[
                                Summary.Value(
                                    tag=tag,
                                    tensor=TensorProto(dtype=7, string_val=[body.encode()]),
                                    metadata=SummaryMetadata(
                                        plugin_data=SummaryMetadata.PluginData(plugin_name="text")
                                    ),
                                )
                            ]
                        )
                    ).SerializeToString()
                )
        elif unit:
            (directory / "axis.json").write_text(json.dumps({"step_unit": unit}))
        writer.write(
            Event(
                step=step,
                wall_time=12345,
                summary=Summary(
                    value=[
                        Summary.Value(tag="Navigation/success_rate", simple_value=82.5),
                        Summary.Value(
                            tag="Reward/total",
                            tensor=TensorProto(dtype=1, float_val=[2.5]),
                            metadata=SummaryMetadata(
                                plugin_data=SummaryMetadata.PluginData(plugin_name="scalars")
                            ),
                        ),
                    ]
                ),
            ).SerializeToString()
        )
    return path


def scalar_events(path: Path) -> list[Any]:
    """Read exported events instead of trusting converter counters."""
    return [
        event
        for event in comparison.event_records(path)
        if any(comparison._scalar(value) for value in event.summary.value)
    ]


def test_total_transitions_divides_exactly_and_retains_values_wall_time_and_original_metadata(
    tmp_path: Path,
) -> None:
    source = tmp_path / "old"
    path = write_events(source, unit="environment_transitions")
    original = path.read_bytes()
    output = tmp_path / "comparison"
    comparison.create_comparison(output, {"ppo": source})
    copied = output / "ppo" / path.name
    events = scalar_events(copied)
    assert len(events) == 1
    assert events[0].step == 120
    assert events[0].wall_time == 12345
    assert events[0].summary.value[0].tag == "Navigation/success_rate"
    assert events[0].summary.value[0].simple_value == 82.5
    assert events[0].summary.value[1].tensor.float_val[0] == 2.5
    assert path.read_bytes() == original
    proof = json.loads((output / "ppo/provenance.json").read_text())
    assert proof["source_files"][0]["sha256"] == comparison.sha256(path)
    assert proof["conversion"]["divide"] == 2048
    steps = json.loads((output / "ppo/original-steps.jsonl").read_text())
    assert steps["original_step"] == 245760
    assert steps["environment_steps"] == 120
    assert steps["scalar_values"] == 2
    text_tags = {
        value.tag
        for event in comparison.event_records(copied)
        for value in event.summary.value
        if value.tensor.string_val
    }
    assert "Original/Run/metric_semantics/text_summary" in text_tags
    assert "Run/comparison_axis/text_summary" in text_tags


def test_known_policy_steps_are_copied_without_scaling_and_runs_stay_separate(
    tmp_path: Path,
) -> None:
    old = tmp_path / "old"
    new = tmp_path / "appo"
    write_events(old, unit="environment_transitions")
    path = write_events(new, step=360, unit="environment_steps")
    comparison.create_comparison(tmp_path / "view", {"ppo": old, "appo": new})
    assert scalar_events(tmp_path / "view/ppo" / path.name)[0].step == 120
    assert scalar_events(tmp_path / "view/appo" / path.name)[0].step == 360
    assert json.loads((tmp_path / "view/appo/axis.json").read_text()) == {
        "step_unit": "environment_steps"
    }


@pytest.mark.parametrize("unit", [None, "iterations", "seconds"])
def test_unknown_units_fail_without_publishing_partial_comparison(
    tmp_path: Path, unit: str | None
) -> None:
    source = tmp_path / "source"
    write_events(source, unit=unit)
    output = tmp_path / "view"
    with pytest.raises(ValueError, match="Step units"):
        comparison.create_comparison(output, {"unknown": source})
    assert not output.exists()


def test_conflicting_axis_marker_and_event_metadata_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_events(source, unit="environment_transitions")
    (source / "axis.json").write_text('{"step_unit":"environment_steps"}')
    with pytest.raises(ValueError, match="conflicting"):
        comparison.create_comparison(tmp_path / "view", {"mixed": source})


def test_nondivisible_step_is_not_rounded_or_silently_dropped(tmp_path: Path) -> None:
    source = tmp_path / "source"
    path = write_events(source, step=245761, unit="environment_transitions")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="not exactly divisible"):
        comparison.create_comparison(tmp_path / "view", {"ppo": source})
    assert path.read_bytes() == before
    assert not (tmp_path / "view").exists()


def test_incomplete_event_tail_is_rejected_without_mutating_original(tmp_path: Path) -> None:
    source = tmp_path / "source"
    path = write_events(source, unit="environment_steps")
    path.write_bytes(path.read_bytes()[:-2])
    before = path.read_bytes()
    with pytest.raises(ValueError, match="Incomplete TFRecord"):
        comparison.create_comparison(tmp_path / "view", {"appo": source})
    assert path.read_bytes() == before


def test_existing_output_cannot_be_overwritten(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_events(source, unit="environment_steps")
    output = tmp_path / "view"
    output.mkdir()
    with pytest.raises(FileExistsError, match="fresh output"):
        comparison.create_comparison(output, {"appo": source})


def test_official_baseline_requires_the_audited_hash(tmp_path: Path) -> None:
    source = tmp_path / "source"
    write_events(source, unit="environment_steps")
    with pytest.raises(ValueError, match="audited source SHA256"):
        comparison.create_comparison(tmp_path / "view", {}, official=source)


def test_audited_baseline_converts_iterations_and_excludes_declared_seconds_curves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.record_writer import RecordWriter

    source = tmp_path / "baseline"
    source.mkdir()
    path = source / "events.out.tfevents.official"
    with path.open("wb") as stream:
        writer = RecordWriter(stream)
        writer.write(Event(file_version="brain.Event:2").SerializeToString())
        for step, tag in ((2, "Metrics/success_rate"), (27, "Train/mean_reward/time")):
            writer.write(
                Event(
                    step=step, summary=Summary(value=[Summary.Value(tag=tag, simple_value=81)])
                ).SerializeToString()
            )
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "tensorboard.json").write_text(
        json.dumps(
            {
                "sha256": comparison.sha256(path),
                "iteration_axis_step_range": [0, 2],
                "time_axis_tags": {"Train/mean_reward/time": {"axis": "seconds"}},
            }
        )
    )
    (evidence / "training.json").write_text(
        json.dumps({"saved_agent_configuration": {"num_steps_per_env": 120}})
    )
    monkeypatch.setattr(comparison, "BASELINE_EVIDENCE", evidence)
    output = tmp_path / "view"
    comparison.create_comparison(output, {}, official=source)
    converted = scalar_events(output / "crazyrl_official" / path.name)
    assert len(converted) == 1
    assert converted[0].step == 240
    assert {value.tag for value in converted[0].summary.value} == {
        "Metrics/success_rate",
        "Navigation/success_rate",
    }
    proof = json.loads((output / "crazyrl_official/provenance.json").read_text())
    assert proof["excluded_time_scalar_values"] == 1


def test_bundled_historical_events_declare_the_2048_transition_axis() -> None:
    directory, files = comparison._source(comparison.HISTORICAL)
    spec = comparison.axis_spec(directory, files)
    assert spec["source_step_unit"] == "environment_transitions"
    assert spec["divide"] == 2048
    steps = [
        event.step
        for path in files
        for event in comparison.event_records(path)
        if any(comparison._scalar(value) for value in event.summary.value)
    ]
    assert min(steps) // 2048 == 120
    assert max(steps) // 2048 == 1_529_640
    assert all(step % 2048 == 0 for step in steps)


def test_direct_script_execution_does_not_shadow_tensorboard_package(tmp_path: Path) -> None:
    """Exercise the documented CLI, including its sibling tensorboard.py launcher."""
    result = subprocess.run(
        [
            sys.executable,
            str(comparison.ROOT / "scripts/compare_training.py"),
            "--output",
            str(tmp_path / "view"),
        ],
        cwd=comparison.ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Policy-step comparison" in result.stdout
    assert (tmp_path / "view/crazyflow_ppo/provenance.json").is_file()
