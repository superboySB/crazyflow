"""Confirm narrow-field BPTT under native 640x480 MuJoCo RGB, never using teacher labels."""

import argparse
import hashlib
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import jax
import numpy as np

from experiments.gap.fov_native.native import FOV87, Stream
from experiments.gap.run import SOURCE, scene
from zuanfeng import camera, deploy, task


def experiment(job: tuple) -> dict:
    """Run 16 original flights on CPU with independent controller memories."""
    assert jax.default_backend() == "cpu"
    file, key = job
    s = scene(jax.random.key(key), 16, False)
    streams = [Stream("raw", FOV87, None, reference=True) for _ in range(16)]
    if file != SOURCE:
        actor = deploy._load(file)
        assert deploy.control_name(actor) == "attitude80"
        for stream in streams:
            stream.net.actor = actor
    ticks = camera.fly(streams, s)["ticks"]
    marks = task.assess(ticks, s)
    assert marks["valid"].all()
    return dict(
        key=np.repeat(key, 16),
        index=np.arange(16),
        first=np.array([a.first for a in streams]),
        q0=np.stack([a.q0 for a in streams]),
        initial=np.asarray(s.initial),
        roll=np.asarray(s.roll),
        success=np.asarray(marks["success"]),
        margin=np.asarray(marks["margin"]),
        collision=np.asarray(marks["collision"]),
        grounded=np.asarray(marks["grounded"]),
        passed=np.asarray(marks["passed"]),
    )


def main() -> None:
    """Save one record per policy with reproducible scene and first-image identifiers."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=int, default=946801)
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--initial", action="store_true")
    p.add_argument("policies", nargs="*", type=Path)
    args = p.parse_args()
    files = ([SOURCE] if args.initial else []) + args.policies
    if not files or min(args.workers, args.batches) < 1:
        p.error("Specify one or more policies, batches and workers")
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    keys = range(args.base, args.base + args.batches)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for file in files:
            tag = "initial" if file == SOURCE else file.stem
            dst = root / f"{tag}.npz"
            if dst.exists():
                raise FileExistsError(dst)
            start = time.monotonic()
            rows = list(pool.map(experiment, [(file, k) for k in keys]))
            arrays = {k: np.concatenate([v[k] for v in rows]) for k in rows[0]}
            sha256 = hashlib.sha256(file.read_bytes()).hexdigest()
            with dst.open("xb") as out:
                np.savez_compressed(out, sha256=sha256, **arrays)
            print(
                tag,
                "success",
                arrays["success"].sum(),
                "/",
                len(arrays["success"]),
                "seconds",
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
