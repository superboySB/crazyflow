"""Evaluate the unretrained NumPy gap corrector using the native MuJoCo renderer."""

import argparse
import hashlib
import time
from pathlib import Path

import jax
import numpy as np
from zuanfeng import bundle, camera, deploy, task

from experiments.gap.dropout import missing_frames
from experiments.gap.followup.infer import Specialist
from experiments.gap.run import scene

HERE = Path(__file__).resolve().parent


class Stream:
    rate = False
    control = "attitude80"

    def __init__(self, path, mode, mask, actor):
        self.net = Specialist(path)
        self.net.params.update(actor)
        self.mask = mask
        self.mode = mode
        self.reset()

    def reset(self):
        self.net.reset()
        self.tick = 0
        self.held = None
        self.first = None

    def predict(self, rgb, roll, pitch):
        missing = self.mask[self.tick] and self.mode != "clean"
        if not missing:
            self.held = deploy.encode(rgb, np.array([roll, pitch], np.float32))
        moments = None if missing and self.mode != "hold" else self.held
        if self.tick == 0:
            self.first = self.held.copy()
        self.tick += 1
        return self.net.predict_moments(moments, roll, pitch)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--replica", action="store_true")
    ap.add_argument("--base", type=int, default=660013)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", type=Path, default=HERE / "weights")
    ap.add_argument("--train-seed", type=int, default=911)
    args = ap.parse_args()
    start = time.monotonic()
    actor = bundle.extract("assets/comparison.npz", 3)
    target = args.out / f"part{args.shard:02}.npz"
    if target.exists():
        raise FileExistsError(target)
    args.out.mkdir(exist_ok=True, parents=True)
    modes = ("clean", "hold", "weight0", "image1", "image10", "weight10")
    if args.replica:
        args.suite = True
    if args.suite:
        # A new common pool for all six independent training seeds.
        args.train_seed = 911 + args.shard // 2
        modes = ("clean", "hold", "image1", "bc4", "bc4image", "bc4hidden", "weight10")
    if args.replica:
        modes = ("bc4", "bc4image", "bc4hidden")
    if args.fresh:
        assert not args.replica and 0 <= args.shard < 24
        args.suite = True
        args.train_seed = 921 + args.shard % 12 // 2
        modes = ("image03", "image1", "weight10", "combined10")
    columns = {}
    for i in range(args.count):
        k = (
            690159
            if args.replica
            else 670092
            if args.suite
            else args.base + args.shard * args.count
        ) + i
        if args.fresh:
            k = 709613 + args.shard // 12 * args.count + i
        key = jax.random.key(k)
        s = scene(key, args.batch, False)
        masks = np.asarray(missing_frames(jax.random.split(key, 3)[1], args.batch)).T
        if args.suite and args.shard % 2:
            iid = jax.random.bernoulli(jax.random.split(key, 3)[1], 0.20, (task.N, args.batch))
            masks = np.asarray(iid.at[0].set(False)).T
        assert not np.any(masks[:, 0])
        row = {
            "training": np.full(args.batch, args.train_seed),
            "iid": np.full(args.batch, args.suite and bool(args.shard % 2)),
            "mask": masks,
            "roll": np.asarray(s.roll),
            "initial": np.asarray(s.initial),
            "seed": np.full(args.batch, k),
        }
        for mode in modes:
            name = mode if mode not in ("clean", "hold") else "weight10"
            path = args.weights / f"seed{args.train_seed}-{name}.npz"
            streams = [Stream(path, mode, m, actor) for m in masks]
            ticks = camera.fly(streams, s)["ticks"]
            marks = task.assess(ticks, s)
            first = np.stack([net.first for net in streams])
            if mode == modes[0]:
                row["first"] = first
            else:
                np.testing.assert_array_equal(first, row["first"])
            assert all(net.tick == task.N for net in streams)
            for field in ("success", "margin", "valid"):
                row[mode + "-" + field] = np.asarray(marks[field])
            row[mode + "-sha"] = np.repeat(
                hashlib.sha256(path.read_bytes()).hexdigest(), args.batch
            )
            print(
                k,
                mode,
                int(row[mode + "-success"].sum()),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        for field, values in row.items():
            columns.setdefault(field, []).append(values)
    np.savez_compressed(target, **{k: np.concatenate(v) for k, v in columns.items()})


if __name__ == "__main__":
    main()
