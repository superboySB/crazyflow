"""Small JAX networks and portable, pickle-free checkpoints."""

import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def init(key, sizes, scale=1.0):
    layers = []
    for i, (m, n) in enumerate(zip(sizes, sizes[1:])):
        w = jax.random.normal(jax.random.fold_in(key, i), (m, n)) / np.sqrt(m)
        layers.append((w * (scale if i == len(sizes) - 2 else 1.0), jnp.zeros(n)))
    return tuple(layers)


def apply(net, x, f=jnp.tanh):
    for w, b in net[:-1]:
        x = f(x @ w + b)
    w, b = net[-1]
    return x @ w + b


def save(net, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez(
        path,
        **{
            f"{tag}{i}": np.asarray(x) for i, layer in enumerate(net) for tag, x in zip("wb", layer)
        },
    )


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return tuple(
            tuple(jnp.asarray(data[f"{k}{i}"]) for k in "wb") for i in range(len(data.files) // 2)
        )


def report(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


class Logger:
    def __init__(self, path):
        self.writer = EventFileWriter(str(Path(path) / "tb"))

    def log(self, step, **items):
        values = [Summary.Value(tag=k, simple_value=float(v)) for k, v in items.items()]
        self.writer.add_event(
            Event(wall_time=time.time(), step=step, summary=Summary(value=values))
        )
        self.writer.flush()

    def close(self):
        self.writer.close()
