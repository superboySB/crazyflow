"""Validation-driven model selection and training records."""

import hashlib
import json
import time

import jax
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import ppo


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Log:
    def __init__(self, path):
        self.start = time.perf_counter()
        self.path = path
        path.mkdir(parents=True, exist_ok=False)
        self.writer = EventFileWriter(str(path / "tensorboard"))
        self.history = []
        self.best = -np.inf

    def record(self, tag, stats, step):
        data = {k: float(v) for k, v in stats.items()}
        if not np.isfinite(list(data.values())).all():
            raise RuntimeError(f"{tag} at step {step}: {data}")
        fields = [Summary.Value(tag=f"{tag}/{k}", simple_value=v) for k, v in data.items()]
        self.writer.add_event(
            Event(wall_time=time.time(), step=step, summary=Summary(value=fields))
        )
        return data

    def validate(self, step, params, stats):
        data = self.record("validation", stats, step)
        row = dict(step=step, seconds=time.perf_counter() - self.start, **data)
        self.history.append(row)
        if row["score"] > self.best:
            self.best = row["score"]
            ppo.save(self.path / "best.npz", params)
            write(self.path / "selection.json", row)
        write(self.path / "history.json", self.history)
        self.writer.flush()
        print(self.path, step, {k: round(x, 5) for k, x in row.items() if k != "step"}, flush=True)

    def finish(self, **config):
        self.writer.close()
        write(
            self.path / "config.json",
            dict(
                **config,
                seconds=time.perf_counter() - self.start,
                device=jax.devices()[0].device_kind,
                sha256=digest(self.path / "best.npz"),
            ),
        )
