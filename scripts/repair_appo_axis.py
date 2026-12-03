#!/usr/bin/env python3
"""Copy APPO events onto the exact collected-policy-step axis recorded in JSONL."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

# Do not let the adjacent tensorboard.py launcher shadow the installed package.
if not __package__:
    sys.path[0] = str(Path(__file__).resolve().parents[1])

from scripts import compare_training as comparison


def _positive_integer(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def load_mapping(jsonl: Path, config: Path) -> tuple[dict[int, dict[str, Any]], int, int]:
    """Use each row's recorded Step, never a guessed constant offset or interpolation."""
    metadata = json.loads(config.read_text())
    training = metadata.get("training_config", metadata)
    worlds = _positive_integer(training.get("num_envs"), "num_envs")
    horizon = _positive_integer(training.get("num_steps"), "num_steps")
    if metadata.get("num_envs", worlds) != worlds:
        raise ValueError("Conflicting num_envs in config")
    if metadata.get("algorithm", training.get("algorithm")) != "APPO":
        raise ValueError("An explicitly APPO config is required")
    rows = {}
    previous_actual = previous_iteration = 0
    for line_number, line in enumerate(jsonl.read_text().splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Empty JSONL row at line {line_number}")
        row = json.loads(line)
        iteration = _positive_integer(row.get("iteration"), "iteration")
        old = _positive_integer(row.get("environment_steps"), "environment_steps")
        collected = _positive_integer(
            row.get("appo_collected_transitions"), "appo_collected_transitions"
        )
        if collected % (worlds * horizon):
            raise ValueError(
                "Collected transitions are not exactly divisible by num_envs*num_steps"
            )
        actual = collected // worlds
        if old not in {iteration * horizon, actual}:
            raise ValueError(f"Step {old} is neither the recorded accepted nor collected axis")
        if actual < iteration * horizon:
            raise ValueError("Collected samples cannot be fewer than accepted rollout samples")
        if old in rows:
            raise ValueError(
                f"Ambiguous duplicate recorded Step {old}; separate resumed runs first"
            )
        if actual <= previous_actual or iteration <= previous_iteration:
            raise ValueError("JSONL collected steps and iterations must increase strictly")
        rows[old] = {"row": row, "line": line_number, "environment_steps": actual}
        previous_actual, previous_iteration = actual, iteration
    if not rows:
        raise ValueError("JSONL contains no APPO rows")
    return rows, worlds, horizon


def _expected_scalar(tag: str, row: dict[str, Any]) -> float | None:
    """Independent value anchors tie source event Steps to their exact JSONL rows."""
    navigation = {
        "success_rate": ("success_rate", 100),
        "collision_rate": ("collision_rate", 100),
        "timeout_rate": ("timeout_rate", 100),
        "instability_rate": ("instability_rate", 100),
        "mean_return": ("episode_return", 1),
        "mean_episode_seconds": ("episode_length", 1 / 15),
    }
    optimization = {
        "policy_loss": "policy_loss",
        "value_loss": "value_loss",
        "kl": "kl",
        "learning_rate": "lr",
        "action_std": "action_std",
        "yaw_std": "action_std_yaw",
        "yaw_saturation": "yaw_saturation",
    }
    group, _, name = tag.partition("/")
    if group == "APPO":
        field, multiplier = "appo_" + name, 1
    elif group == "Navigation" and name in navigation:
        field, multiplier = navigation[name]
    elif group == "Optimization" and name in optimization:
        field, multiplier = optimization[name], 1
    elif group == "Performance" and name in {"update_fps", "end_to_end_fps"}:
        field = "samples_per_second" if name == "update_fps" else "end_to_end_samples_per_second"
        multiplier = 1
    else:
        return None
    if field not in row:
        raise ValueError(f"Event anchor {tag} has no corresponding JSONL field {field}")
    return float(row[field]) * multiplier


def _validate_scalar(value: Any, expected: float) -> None:
    if value.HasField("simple_value"):
        actual = value.simple_value
        rounded = struct.unpack("<f", struct.pack("<f", expected))[0]
    else:
        from tensorboard.util.tensor_util import make_ndarray

        array = make_ndarray(value.tensor)
        if array.size != 1:
            raise ValueError(f"Scalar {value.tag} has a non-scalar tensor payload")
        actual = float(array.item())
        rounded = float(array.dtype.type(expected))
    if not math.isfinite(actual) or actual != rounded:
        raise ValueError(f"Event/JSONL scalar mismatch for {value.tag}: {actual} != {rounded}")


def _repair(source: Path, jsonl: Path, config: Path, target: Path) -> dict[str, Any]:
    from tensorboard.summary.writer.record_writer import RecordWriter

    directory, files = comparison._source(source)
    inputs = [*files, jsonl, config]
    if (directory / "axis.json").exists():
        inputs.append(directory / "axis.json")
    originals = [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": comparison.sha256(path)}
        for path in inputs
    ]
    rows, worlds, horizon = load_mapping(jsonl, config)
    axis = comparison.axis_spec(directory, files)
    if axis["source_step_unit"] != comparison.STEP_UNIT:
        raise ValueError("APPO repair requires an explicit per-environment policy Step source")
    for evidence in axis["evidence"]:
        count = evidence.get("num_envs", evidence.get("contents", {}).get("num_envs", worlds))
        if count != worlds:
            raise ValueError("Event metadata num_envs disagrees with JSONL config")
    target.mkdir()
    mapping: dict[int, dict[str, Any]] = {}
    outputs = []
    for path in files:
        destination = target / path.name
        records = scalars = 0
        with destination.open("wb") as stream:
            writer = RecordWriter(stream)
            for event in comparison.event_records(path):
                old = event.step
                has_scalar = any(comparison._scalar(value) for value in event.summary.value)
                if has_scalar or old:
                    if old not in rows:
                        raise ValueError(f"No exact JSONL mapping for event Step {old} in {path}")
                    match = rows[old]
                    event.step = match["environment_steps"]
                for value in event.summary.value:
                    if comparison._scalar(value):
                        if value.tag.endswith("/time"):
                            raise ValueError(f"Mixed time/policy Step axes: {value.tag}")
                        entry = mapping.setdefault(
                            old,
                            {
                                "original_step": old,
                                "environment_steps": event.step,
                                "jsonl_line": rows[old]["line"],
                                "iteration": rows[old]["row"]["iteration"],
                                "scalar_values": 0,
                                "validated_anchors": 0,
                            },
                        )
                        expected = _expected_scalar(value.tag, rows[old]["row"])
                        if expected is not None:
                            _validate_scalar(value, expected)
                            entry["validated_anchors"] += 1
                        entry["scalar_values"] += 1
                        scalars += 1
                    elif value.tag in {
                        "Run/config/text_summary",
                        "Run/metric_semantics/text_summary",
                    }:
                        if value.tag == "Run/config/text_summary":
                            for body in value.tensor.string_val:
                                recorded = comparison._config(body.decode())
                                train = recorded.get("training_config", recorded)
                                if train.get("num_steps", horizon) != horizon:
                                    raise ValueError("Event num_steps disagrees with JSONL config")
                        value.tag = "Original/" + value.tag
                writer.write(event.SerializeToString())
                records += 1
            writer.write(
                comparison._text_event(
                    "APPO axis repair COPY: scalar Step is cumulative policy steps "
                    "per environment. "
                    "Exact per-row mapping = JSONL appo_collected_transitions / num_envs. "
                    "No offsets or interpolation. Scalar payloads and wall_time preserved. "
                    "Original/* metadata describes the source axis. See provenance.json "
                    "and original-steps.jsonl."
                ).SerializeToString()
            )
        outputs.append(
            {
                "path": destination.name,
                "sha256": comparison.sha256(destination),
                "records": records + 1,
                "scalar_values": scalars,
            }
        )
    if not mapping or any(entry["validated_anchors"] == 0 for entry in mapping.values()):
        raise ValueError("Each logged scalar Step needs at least one matching JSONL value anchor")
    for path, original in zip(inputs, originals, strict=True):
        if comparison.sha256(path) != original["sha256"]:
            raise ValueError(f"Source changed while copying {path}; snapshot it and retry")
    (target / "axis.json").write_text(
        json.dumps({"step_unit": comparison.STEP_UNIT, "num_envs": worlds}) + "\n"
    )
    with (target / "original-steps.jsonl").open("w") as stream:
        for old in sorted(mapping):
            stream.write(json.dumps(mapping[old]) + "\n")
    provenance = {
        "schema_version": 1,
        "kind": "copy-only exact APPO collected-axis repair",
        "step_unit": comparison.STEP_UNIT,
        "num_envs": worlds,
        "num_steps": horizon,
        "conversion": (
            "JSONL appo_collected_transitions / num_envs, joined by recorded environment_steps"
        ),
        "source_axis_evidence": axis,
        "source_files": originals,
        "output_files": outputs,
        "original_step_map": "original-steps.jsonl",
        "original_step_map_sha256": comparison.sha256(target / "original-steps.jsonl"),
        "tool": {
            "path": str(Path(__file__).resolve()),
            "sha256": comparison.sha256(Path(__file__)),
        },
        "mapped_steps": len(mapping),
        "changed_steps": sum(old != entry["environment_steps"] for old, entry in mapping.items()),
        "preserved": "Every scalar tag, serialized value/metadata payload, and event wall_time",
        "original_events_modified": False,
        "validation": (
            "Strict TFRecord CRCs, exact integer mapping, JSONL scalar anchors, input hashes stable"
        ),
    }
    (target / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def repair_axis(source: Path, jsonl: Path, config: Path, output: Path) -> dict[str, Any]:
    """Publish only a complete validated view in a fresh directory beside the originals."""
    source, jsonl, config, output = (path.resolve() for path in (source, jsonl, config, output))
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    directory, _ = comparison._source(source)
    for original in (directory, jsonl.parent, config.parent):
        if output.is_relative_to(original) or original.is_relative_to(output):
            raise ValueError("Repair output must be separate from original event/JSONL directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".appo-axis-repair-", dir=output.parent) as temporary:
        staging = Path(temporary) / "view"
        provenance = _repair(source, jsonl, config, staging)
        staging.rename(output)
    return provenance


def main() -> None:
    """Create a validated copy from a frozen event/JSONL snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", required=True, type=Path)
    parser.add_argument("--jsonl", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="Defaults to config.json beside the JSONL")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        proof = repair_axis(
            args.logdir, args.jsonl, args.config or args.jsonl.parent / "config.json", args.output
        )
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(
        f"APPO collected-axis copy: {args.output.resolve()} "
        f"({proof['changed_steps']} Steps corrected)"
    )


if __name__ == "__main__":
    main()
