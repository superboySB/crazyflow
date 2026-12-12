"""Write scalar summaries alongside the original JSONL records."""

import time
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.record_writer import RecordWriter


class _SummaryConfig(TypedDict):
    """Training metric names in the order emitted by the optimizer."""

    update_names: list[str]


def log_record(
    out: Path, record: Mapping[str, int | float | list[float]], config: _SummaryConfig
) -> None:
    """Append one validation step and its training and timing metrics to the event file.

    The initial validation has no optimizer measurements, so its update list is empty.
    """
    directory = out / "tensorboard"
    directory.mkdir(exist_ok=True)
    path = directory / "events.out.tfevents.0000000000.zuanfeng"
    progress = {
        "seconds",
        "samples",
        "train_seconds",
        "compile_seconds",
        "decisions_per_second",
        "peak_mib",
    }
    scalars = {}
    for name, value in record.items():
        if name == "update":
            scalars.update((f"train/{k}", v) for k, v in zip(config["update_names"], value))
        elif name != "step":
            group = "progress" if name in progress else "validation"
            scalars[f"{group}/{name}"] = value
    summary = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in scalars.items()])
    now = time.time()
    with path.open("ab") as stream:
        writer = RecordWriter(stream)
        if stream.tell() == 0:
            writer.write(Event(wall_time=now, file_version="brain.Event:2").SerializeToString())
        writer.write(Event(wall_time=now, step=record["step"], summary=summary).SerializeToString())
