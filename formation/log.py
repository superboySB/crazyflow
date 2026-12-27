"""TensorBoard metrics and portable release checkpoints."""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


class Log:
    """One fresh run directory with TensorBoard data and a validation winner."""

    def __init__(self, folder, metadata):
        """Create an empty output directory with immutable run metadata."""
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=False, parents=True)
        self.writer = EventFileWriter(str(self.folder / "tensorboard"))
        self.metadata = metadata
        (self.folder / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def write(self, step, scalars):
        """Flush one scalar summary to TensorBoard and standard output."""
        vals = [Summary.Value(tag=k, simple_value=float(x)) for k, x in scalars.items()]
        self.writer.add_event(Event(wall_time=time.time(), step=step, summary=Summary(value=vals)))
        self.writer.flush()
        print(step, " ".join(f"{k}={float(v):.5f}" for k, v in scalars.items()), flush=True)

    def checkpoint(self, params, step, result):
        """Replace the winning inference network and its selection metadata."""
        values = dict(step=step, result=float(result), meta=json.dumps(self.metadata))
        values.update({f"p{i}": np.asarray(p) for i, p in enumerate(jax.tree.leaves(params))})
        np.savez(self.folder / "best.npz", **values)


def read(path):
    """Read the three inference layers and JSON calibration without pickling."""
    with np.load(path, allow_pickle=False) as d:
        net = [(jnp.asarray(d[f"p{i}"]), jnp.asarray(d[f"p{i + 1}"])) for i in (0, 2, 4)]
        return net, json.loads(str(d["meta"]))
