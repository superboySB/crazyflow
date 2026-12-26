"""Write stage metrics alongside the original JSONL records."""

import time
from pathlib import Path

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.record_writer import RecordWriter


def log_record(out: Path, step: int, stage: str, seconds: float, metrics: dict[str, float]) -> None:
    """Use global steps so summaries from consecutive stages share one time axis."""
    directory = out / "tensorboard"
    directory.mkdir(exist_ok=True)
    path = directory / "events.out.tfevents.0000000000.rgb_yopo"
    values = [Summary.Value(tag=f"train/{stage}/{k}", simple_value=v) for k, v in metrics.items()]
    values.append(Summary.Value(tag="progress/seconds", simple_value=seconds))
    now = time.time()
    with path.open("ab") as stream:
        writer = RecordWriter(stream)
        if stream.tell() == 0:
            writer.write(Event(wall_time=now, file_version="brain.Event:2").SerializeToString())
        event = Event(wall_time=now, step=step, summary=Summary(value=values))
        writer.write(event.SerializeToString())
