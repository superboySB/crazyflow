#!/usr/bin/env python3
"""Create immutable TensorBoard comparison copies on the policy-step axis."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]
# Direct script execution otherwise lets scripts/tensorboard.py shadow the
# installed tensorboard package. Module imports already have a safe path.
if not __package__ and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)
HISTORICAL = ROOT / "assets/trained_policies/crazyflow/tensorboard"
BASELINE_EVIDENCE = ROOT / "assets/trained_policies/baseline/evidence"
STEP_UNIT = "environment_steps"


def sha256(path: Path) -> str:
    """Hash the complete original file, including its TFRecord framing."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def event_records(path: Path) -> Iterator[Any]:
    """Read complete CRC-checked TFRecords; never silently omit a corrupt tail."""
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c

    with path.open("rb") as stream:
        while header := stream.read(12):
            if len(header) != 12 or struct.unpack("<I", header[8:])[0] != masked_crc32c(header[:8]):
                raise ValueError(f"Invalid TFRecord header in {path}")
            length = struct.unpack("<Q", header[:8])[0]
            payload = stream.read(length)
            footer = stream.read(4)
            if len(payload) != length or len(footer) != 4:
                raise ValueError(f"Incomplete TFRecord in {path}; snapshot a flushed log first")
            if struct.unpack("<I", footer)[0] != masked_crc32c(payload):
                raise ValueError(f"Invalid TFRecord payload checksum in {path}")
            yield Event.FromString(payload)


def _source(path: Path) -> tuple[Path, list[Path]]:
    path = path.resolve()
    if path.is_file():
        return path.parent, [path]
    if not list(path.glob("events.out.tfevents.*")) and (path / "tensorboard").is_dir():
        path /= "tensorboard"
    files = sorted(path.glob("events.out.tfevents.*"))
    if not files:
        raise ValueError(f"No TensorBoard event files in {path}")
    return path, files


def _scalar(value: Any) -> bool:
    return value.HasField("simple_value") or (
        value.HasField("tensor") and value.metadata.plugin_data.plugin_name == "scalars"
    )


def _config(text: str) -> dict[str, Any]:
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text[8:-4]
    return json.loads(text)


def axis_spec(directory: Path, files: list[Path]) -> dict[str, Any]:
    """Require an explicit axis marker or the event's own recorded unit declaration."""
    marker = directory / "axis.json"
    spec = json.loads(marker.read_text()) if marker.exists() else {}
    units = {spec["step_unit"]} if "step_unit" in spec else set()
    populations = {spec["num_envs"]} if "num_envs" in spec else set()
    evidence: list[dict[str, Any]] = []
    if marker.exists():
        evidence.append({"path": str(marker), "sha256": sha256(marker), "contents": spec})
    for path in files:
        for event in event_records(path):
            for value in event.summary.value:
                if value.metadata.plugin_data.plugin_name != "text":
                    continue
                texts = [item.decode("utf-8") for item in value.tensor.string_val]
                if value.tag == "Run/metric_semantics/text_summary":
                    for text in texts:
                        if text.startswith("Scalar Step is total environment transitions."):
                            units.add("environment_transitions")
                        elif "Scalar Step is cumulative policy steps per environment" in text:
                            units.add(STEP_UNIT)
                        evidence.append({"event_file": path.name, "tag": value.tag, "text": text})
                if value.tag == "Run/config/text_summary":
                    for text in texts:
                        metadata = _config(text)
                        count = metadata.get(
                            "num_envs", metadata.get("training_config", {}).get("num_envs")
                        )
                        if isinstance(count, int) and not isinstance(count, bool):
                            populations.add(count)
                            evidence.append(
                                {"event_file": path.name, "tag": value.tag, "num_envs": count}
                            )
    if len(units) != 1 or next(iter(units), None) not in {STEP_UNIT, "environment_transitions"}:
        raise ValueError(f"Unknown or conflicting Step units in {directory}: {sorted(units)}")
    unit = units.pop()
    if unit == "environment_transitions":
        if len(populations) != 1 or not all(
            isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in populations
        ):
            raise ValueError(
                f"A unique positive num_envs is required for transitions in {directory}"
            )
        divisor = populations.pop()
    else:
        divisor = 1
    return {"source_step_unit": unit, "multiply": 1, "divide": divisor, "evidence": evidence}


def baseline_spec(files: list[Path]) -> dict[str, Any]:
    """Accept only the archived official baseline whose units and hash were audited."""
    axis_file = BASELINE_EVIDENCE / "tensorboard.json"
    training_file = BASELINE_EVIDENCE / "training.json"
    evidence = json.loads(axis_file.read_text())
    training = json.loads(training_file.read_text())
    if len(files) != 1 or sha256(files[0]) != evidence["sha256"]:
        raise ValueError("Official baseline events do not match the audited source SHA256")
    horizon = training["saved_agent_configuration"]["num_steps_per_env"]
    return {
        "source_step_unit": "logged_ppo_iteration_index",
        "multiply": horizon,
        "divide": 1,
        "exclude_tags": sorted(evidence["time_axis_tags"]),
        "tag_aliases": {
            "Metrics/success_rate": "Navigation/success_rate",
            "Metrics/Died/collision": "Navigation/collision_rate",
            "Metrics/time_out_rate": "Navigation/timeout_rate",
        },
        "iteration_range": evidence["iteration_axis_step_range"],
        "evidence": [
            {"path": str(path), "sha256": sha256(path)} for path in (axis_file, training_file)
        ],
        "note": (
            "Step = recorded iteration index * horizon; index 0 remains 0. "
            "This is not proof of training lineage or total interactions. "
            "Reward functions and curriculum differ from APPO."
        ),
    }


def _text_event(text: str) -> Any:
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary, SummaryMetadata
    from tensorboard.compat.proto.tensor_pb2 import TensorProto

    return Event(
        step=0,
        summary=Summary(
            value=[
                Summary.Value(
                    tag="Run/comparison_axis/text_summary",
                    tensor=TensorProto(dtype=7, string_val=[text.encode()]),
                    metadata=SummaryMetadata(
                        plugin_data=SummaryMetadata.PluginData(plugin_name="text")
                    ),
                )
            ]
        ),
    )


def convert_run(source: Path, target: Path, *, official: bool = False) -> dict[str, Any]:
    """Copy every event, change only its axis and retain an auditable original-Step map."""
    from tensorboard.summary.writer.record_writer import RecordWriter

    directory, files = _source(source)
    originals = [
        {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in files
    ]
    spec = baseline_spec(files) if official else axis_spec(directory, files)
    target.mkdir()
    mapping: dict[tuple[str, int], dict[str, Any]] = {}
    output_files = []
    skipped = 0
    for path, original in zip(files, originals, strict=True):
        destination = target / path.name
        records = scalar_values = 0
        with destination.open("wb") as stream:
            writer = RecordWriter(stream)
            for event in event_records(path):
                excluded = set(spec.get("exclude_tags", []))
                values = []
                scalars = 0
                for value in event.summary.value:
                    if value.tag in excluded:
                        skipped += 1
                        continue
                    if _scalar(value):
                        if value.tag.endswith("/time"):
                            raise ValueError(f"Mixed time/policy Step axes in {path}: {value.tag}")
                        scalars += 1
                    elif value.tag in {
                        "Run/metric_semantics/text_summary",
                        "Run/config/text_summary",
                    }:
                        value.tag = "Original/" + value.tag
                    values.append(value)
                    alias = spec.get("tag_aliases", {}).get(value.tag)
                    if alias:
                        copied = type(value)()
                        copied.CopyFrom(value)
                        copied.tag = alias
                        values.append(copied)
                if event.HasField("summary") and not values:
                    continue
                if event.HasField("summary"):
                    del event.summary.value[:]
                    event.summary.value.extend(values)
                old_step = event.step
                if old_step < 0 or old_step % spec["divide"]:
                    raise ValueError(
                        f"Step {old_step} is not exactly divisible by {spec['divide']} in {path}"
                    )
                if (
                    official
                    and scalars
                    and not spec["iteration_range"][0] <= old_step <= spec["iteration_range"][1]
                ):
                    raise ValueError("Official baseline iteration is outside its audited range")
                event.step = old_step // spec["divide"] * spec["multiply"]
                writer.write(event.SerializeToString())
                records += 1
                scalar_values += scalars
                if scalars:
                    entry = mapping.setdefault(
                        (path.name, old_step),
                        {
                            "source_file": path.name,
                            "original_step": old_step,
                            "environment_steps": event.step,
                            "scalar_values": 0,
                        },
                    )
                    entry["scalar_values"] += scalars
            writer.write(
                _text_event(
                    "Comparison COPY: scalar Step is cumulative policy steps per environment. "
                    f"original_step * {spec['multiply']} / {spec['divide']}; "
                    "original events and values are unchanged at the source. "
                    "See provenance.json and original-steps.jsonl. "
                    "Original/* text retains the source metadata; it describes the original axis."
                ).SerializeToString()
            )
        if sha256(path) != original["sha256"]:
            raise ValueError(f"Source changed while copying {path}; flush/snapshot it and retry")
        output_files.append(
            {
                "path": destination.name,
                "sha256": sha256(destination),
                "records": records + 1,
                "original_scalar_values": scalar_values,
            }
        )
    (target / "axis.json").write_text(json.dumps({"step_unit": STEP_UNIT}) + "\n")
    with (target / "original-steps.jsonl").open("w") as stream:
        for key in sorted(mapping):
            stream.write(json.dumps(mapping[key]) + "\n")
    provenance = {
        "schema_version": 1,
        "step_unit": STEP_UNIT,
        "source_directory": str(directory),
        "conversion": spec,
        "source_files": originals,
        "output_files": output_files,
        "original_step_map": "original-steps.jsonl",
        "excluded_time_scalar_values": skipped,
        "preserved": (
            "Scalar tags, values, wall_time and original metadata; official baseline "
            "additionally receives only the declared navigation outcome aliases."
        ),
    }
    (target / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def create_comparison(output: Path, runs: dict[str, Path], *, official: Path | None = None) -> None:
    """Stage a complete comparison then publish it; refuse overwriting any previous view."""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    if official is not None:
        if "crazyrl_official" in runs:
            raise ValueError("crazyrl_official is reserved for the audited baseline")
        runs = {**runs, "crazyrl_official": official}
    for name, source in runs.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid run name: {name}")
        directory, _ = _source(source)
        if output.is_relative_to(directory) or directory.is_relative_to(output):
            raise ValueError("Comparison output must be separate from original event directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".training-comparison-", dir=output.parent
    ) as temporary:
        staging = Path(temporary) / "view"
        staging.mkdir()
        for name, source in runs.items():
            convert_run(source, staging / name, official=name == "crazyrl_official")
        (staging / "comparison.json").write_text(
            json.dumps(
                {
                    "step_unit": STEP_UNIT,
                    "runs": list(runs),
                    "kind": "immutable comparison snapshot",
                    "original_events_modified": False,
                },
                indent=2,
            )
            + "\n"
        )
        staging.rename(output)


def main() -> None:
    """Combine the corrected historical PPO copy and explicitly known-unit runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--run", action="append", default=[], metavar="NAME=LOGDIR")
    parser.add_argument(
        "--official-baseline",
        type=Path,
        help="Optional hash-matching archived official baseline events",
    )
    args = parser.parse_args()
    runs = {"crazyflow_ppo": HISTORICAL}
    for value in args.run:
        name, separator, path = value.partition("=")
        if not separator or not path or name in runs:
            parser.error("--run requires a unique NAME=LOGDIR")
        runs[name] = Path(path)
    try:
        create_comparison(args.output, runs, official=args.official_baseline)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    print(f"Policy-step comparison: {args.output.resolve()}")


if __name__ == "__main__":
    main()
