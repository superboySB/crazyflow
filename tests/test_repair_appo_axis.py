"""Exact JSONL/event joins prevent silent APPO sample-axis corruption."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from scripts import compare_training as comparison
from scripts import repair_appo_axis as repair

if TYPE_CHECKING:
    from pathlib import Path


def fixture_run(tmp_path: Path, *, mixed: bool = False) -> tuple[Path, Path, Path]:
    """Real event records include a drop and both scalar serialization formats."""
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.summary.writer.record_writer import RecordWriter

    source = tmp_path / "original"
    source.mkdir()
    (source / "axis.json").write_text('{"step_unit":"environment_steps","num_envs":4}')
    config = source / "config.json"
    config.write_text(
        json.dumps({"algorithm": "APPO", "training_config": {"num_envs": 4, "num_steps": 120}})
    )
    rows = [
        {
            "iteration": iteration,
            "environment_steps": 480 if mixed and iteration == 3 else iteration * 120,
            "appo_collected_transitions": actual * 4,
            "success_rate": iteration / 8,
        }
        for iteration, actual in enumerate((120, 360, 480), 1)
    ]
    jsonl = source / "training.jsonl"
    jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    events = source / "events.out.tfevents.test"
    with events.open("wb") as stream:
        writer = RecordWriter(stream)
        writer.write(Event(file_version="brain.Event:2").SerializeToString())
        for row in rows:
            writer.write(
                Event(
                    step=row["environment_steps"],
                    wall_time=1_700_000_000 + row["iteration"] * 7.5,
                    summary=Summary(
                        value=[
                            Summary.Value(
                                tag="Navigation/success_rate",
                                simple_value=row["success_rate"] * 100,
                            ),
                            Summary.Value(
                                tag="APPO/collected_transitions",
                                tensor=TensorProto(
                                    dtype=1, float_val=[row["appo_collected_transitions"]]
                                ),
                                metadata=SummaryMetadata(
                                    plugin_data=SummaryMetadata.PluginData(plugin_name="scalars")
                                ),
                            ),
                            Summary.Value(tag="Reward/unchanged", simple_value=-3.75),
                        ]
                    ),
                ).SerializeToString()
            )
    return events, jsonl, config


def scalar_events(path: Path) -> list[Any]:
    return [
        event
        for event in comparison.event_records(path)
        if any(comparison._scalar(value) for value in event.summary.value)
    ]


@pytest.mark.parametrize("mixed", [False, True])
def test_exact_one_drop_repair_preserves_all_payloads_times_and_source_bytes(
    tmp_path: Path, mixed: bool
) -> None:
    events, jsonl, config = fixture_run(tmp_path, mixed=mixed)
    before = {path: path.read_bytes() for path in (events, jsonl, config)}
    original = scalar_events(events)
    output = tmp_path / "corrected"
    proof = repair.repair_axis(events.parent, jsonl, config, output)
    copied = scalar_events(output / events.name)
    assert [event.step for event in copied] == [120, 360, 480]
    for left, right in zip(original, copied, strict=True):
        assert left.wall_time == right.wall_time
        assert left.summary.SerializeToString() == right.summary.SerializeToString()
    assert all(path.read_bytes() == content for path, content in before.items())
    assert proof["changed_steps"] == (1 if mixed else 2)
    assert proof["mapped_steps"] == 3
    assert proof["source_files"][0]["sha256"] == comparison.sha256(events)
    assert proof["output_files"][0]["sha256"] == comparison.sha256(output / events.name)
    mapping = [
        json.loads(line) for line in (output / "original-steps.jsonl").read_text().splitlines()
    ]
    assert [row["environment_steps"] for row in mapping] == [120, 360, 480]
    assert [row["iteration"] for row in mapping] == [1, 2, 3]
    assert all(row["validated_anchors"] == 2 for row in mapping)
    assert json.loads((output / "axis.json").read_text())["step_unit"] == "environment_steps"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ("duplicate", "duplicate recorded Step"),
        ("indivisible", "not exactly divisible"),
        ("wrong_axis", "neither the recorded"),
        ("missing_row", "No exact JSONL mapping"),
        ("mismatched_value", "scalar mismatch"),
    ],
)
def test_ambiguous_or_inconsistent_mapping_never_publishes_partial_output(
    tmp_path: Path, change: str, match: str
) -> None:
    events, jsonl, config = fixture_run(tmp_path)
    rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
    if change == "duplicate":
        rows[1]["environment_steps"] = rows[0]["environment_steps"]
        # Keep the alternative allowed axis so duplicate ambiguity is the failure.
        rows[1]["iteration"] = 1
    elif change == "indivisible":
        rows[1]["appo_collected_transitions"] += 1
    elif change == "wrong_axis":
        rows[1]["environment_steps"] = 241
    elif change == "missing_row":
        del rows[1]
    else:
        rows[1]["success_rate"] = 0.5
    jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows))
    before = events.read_bytes()
    with pytest.raises(ValueError, match=match):
        repair.repair_axis(events.parent, jsonl, config, tmp_path / "corrected")
    assert events.read_bytes() == before
    assert not (tmp_path / "corrected").exists()


@pytest.mark.parametrize("damage", ["truncated", "checksum"])
def test_corrupt_event_records_are_rejected(tmp_path: Path, damage: str) -> None:
    events, jsonl, config = fixture_run(tmp_path)
    content = bytearray(events.read_bytes())
    if damage == "truncated":
        del content[-3:]
    else:
        content[-5] ^= 1
    events.write_bytes(content)
    with pytest.raises(ValueError, match="TFRecord"):
        repair.repair_axis(events.parent, jsonl, config, tmp_path / "corrected")
    assert events.read_bytes() == content


def test_event_population_must_match_config(tmp_path: Path) -> None:
    events, jsonl, config = fixture_run(tmp_path)
    (events.parent / "axis.json").write_text('{"step_unit":"environment_steps","num_envs":8}')
    with pytest.raises(ValueError, match="num_envs disagrees"):
        repair.repair_axis(events.parent, jsonl, config, tmp_path / "corrected")


@pytest.mark.parametrize("unit", ["seconds", "environment_transitions"])
def test_unknown_or_total_transition_source_is_not_guessed(tmp_path: Path, unit: str) -> None:
    events, jsonl, config = fixture_run(tmp_path)
    (events.parent / "axis.json").write_text(json.dumps({"step_unit": unit, "num_envs": 4}))
    with pytest.raises(ValueError, match="Step units|per-environment policy Step"):
        repair.repair_axis(events.parent, jsonl, config, tmp_path / "corrected")


def test_seconds_tag_cannot_be_misinterpreted_as_policy_steps(tmp_path: Path) -> None:
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.record_writer import RecordWriter

    events, jsonl, config = fixture_run(tmp_path)
    with events.open("ab") as stream:
        RecordWriter(stream).write(
            Event(
                step=120,
                summary=Summary(value=[Summary.Value(tag="Train/reward/time", simple_value=3)]),
            ).SerializeToString()
        )
    with pytest.raises(ValueError, match="Mixed time/policy"):
        repair.repair_axis(events.parent, jsonl, config, tmp_path / "corrected")


def test_output_never_overwrites_or_is_nested_in_originals(tmp_path: Path) -> None:
    events, jsonl, config = fixture_run(tmp_path)
    with pytest.raises(FileExistsError, match="fresh output"):
        repair.repair_axis(events.parent, jsonl, config, events.parent)
    with pytest.raises(ValueError, match="separate"):
        repair.repair_axis(events.parent, jsonl, config, events.parent / "view")


def test_direct_cli_and_repaired_view_can_be_used_by_comparison(tmp_path: Path) -> None:
    events, jsonl, _ = fixture_run(tmp_path, mixed=True)
    output = tmp_path / "corrected"
    result = subprocess.run(
        [
            sys.executable,
            str(comparison.ROOT / "scripts/repair_appo_axis.py"),
            "--logdir",
            str(events.parent),
            "--jsonl",
            str(jsonl),
            "--output",
            str(output),
        ],
        cwd=comparison.ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "1 Steps corrected" in result.stdout
    comparison.create_comparison(tmp_path / "combined", {"appo": output})
    assert [event.step for event in scalar_events(tmp_path / "combined/appo" / events.name)] == [
        120,
        360,
        480,
    ]
