"""Record synchronized 120 degree and 87 x 58 degree views on expert-3 flights."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
from zuanfeng import camera, deploy, task

from experiments.gap.fov_native.native import FOV87, Reference, measure, sensor
from experiments.gap.run import scene

GROUPS = {"train": range(955100, 955356), "probe": range(955500, 955532)}
SHAPES = {"full": (8,), "crop": (8,), "gate": (), "angles": (2,)}


class Recorder:
    rate = False
    control = "attitude80"

    def __init__(self):
        self.expert = Reference()

    def reset(self):
        self.expert.reset()
        self.rows = []

    def predict(self, rgb, roll, pitch):
        rp = np.asarray([roll, pitch], np.float32)
        full = deploy.encode(rgb, rp)
        u = self.expert.step(full, roll, pitch, False)
        crop, edge, peak = measure(sensor(rgb, FOV87), roll, pitch)
        gate = bool(edge > 25.5 or peak <= 7.65)
        self.rows.append((full, crop, gate, rp))
        return u


def validate(data, n):
    assert set(data) == set(SHAPES)
    for k, tail in SHAPES.items():
        a = data[k]
        assert a.shape == (32, n, *tail) and np.isfinite(a).all(), k
        assert a.dtype == (np.bool_ if k == "gate" else np.float32)


def collect(directory, key):
    target = directory / f"expert-{key}.npz"
    streams = [Recorder() for _ in range(16)]
    world = scene(jax.random.key(key), 16, False)
    ticks = camera.fly(streams, world)["ticks"]
    if not np.asarray(task.assess(ticks, world)["valid"]).all():
        raise ValueError(f"Invalid teacher rollout at key {key}")
    data = {}
    for index, field in enumerate(SHAPES):
        dtype = np.bool_ if field == "gate" else np.float32
        data[field] = np.asarray([[r[index] for r in s.rows] for s in streams], dtype).swapaxes(0, 1)
    validate(data, 16)
    with target.open("xb") as f:
        np.savez_compressed(f, **data)
    print(key, int(data["gate"].sum()), flush=True)


def merge(source, out):
    stats = {}
    for name, keys in GROUPS.items():
        chunks = []
        for key in keys:
            with np.load(source / f"expert-{key}.npz") as f:
                row = dict(f)
            validate(row, 16)
            chunks.append(row)
        data = {k: np.concatenate([r[k] for r in chunks], axis=1) for k in SHAPES}
        validate(data, len(keys) * 16)
        file = out / f"roi-native-{name}.npz"
        with file.open("xb") as f:
            np.savez_compressed(f, **data)
        stats[name] = dict(
            first_key=keys.start, last_key=keys.stop - 1, worlds=len(keys) * 16,
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            gate=int(data["gate"].sum()), gate_first=int(data["gate"][0].sum()),
            gate_ticks_1_to_19=int(data["gate"][1:20].sum()),
            arrays={k: dict(shape=list(a.shape), dtype=str(a.dtype),
                            sha256=hashlib.sha256(a.tobytes()).hexdigest()) for k, a in data.items()},
        )
    print(json.dumps(stats, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--merge", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.merge:
        merge(args.merge, args.out)
        return
    assert jax.default_backend() == "cpu" and 0 <= args.shard < args.workers
    keys = [k for group in GROUPS.values() for k in group]
    for key in keys[args.shard::args.workers]:
        collect(args.out, key)


if __name__ == "__main__":
    main()
