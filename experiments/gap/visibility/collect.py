"""Record unmodified MuJoCo flights on CPU and collect a compact per-frame trace."""

import argparse
import hashlib
import time
from pathlib import Path

import jax
import mujoco
import numpy as np

from zuanfeng import camera, deploy, task

MODEL = Path("assets/comparison.npz")
HERE = Path(__file__).resolve().parent
BATCH = 8
BASE = 130770
BANDS = {"normal": (0, 30), "steep": (65, 70)}


def sample(band, key, demo=False):
    if demo:
        angle = 15.0 if band == "normal" else 67.5
        return task.sample(jax.random.key(key), 1, roll=np.radians(angle))
    lo, hi = BANDS[band]
    return task.sample(jax.random.key(key), BATCH, min_roll=lo, max_roll=hi)


def fly(s):
    controllers = [deploy.RGBPolicy(MODEL) for _ in s.initial]
    flight = camera.fly(controllers, s, record=True)
    marks = task.assess(flight["ticks"], s)
    rgb = flight["rgb"]
    assert rgb.shape == (32, len(controllers), 480, 640, 3) and rgb.dtype == np.uint8
    assert np.asarray(marks["valid"]).all()
    return flight, controllers, marks


def record(path, band, key, demo):
    s = sample(band, key, demo)
    f, controllers, marks = fly(s)
    images = f["rgb"]
    lit = images[..., 2] > 0
    edge = np.stack(
        [
            lit[:, :, :, 0].any(-1),
            lit[:, :, :, -1].any(-1),
            lit[:, :, 0, :].any(-1),
            lit[:, :, -1, :].any(-1),
        ],
        -1,
    )
    digest = np.asarray(
        [[hashlib.blake2b(frame, digest_size=8).hexdigest() for frame in batch] for batch in images]
    )
    observed = np.asarray([ctl.expert_index for ctl in controllers])
    ticks = f["ticks"].reshape((-1, len(controllers), 17))
    overlap = np.asarray(task.geometry(ticks, s.roll, s.half)[0])
    assert overlap.any(axis=0).all()
    fields = dict(
        roll=s.roll,
        half=s.half,
        expert=observed,
        state=f["state"],
        rp=f["roll_pitch"],
        cmd=f["action"],
        pixels=lit.sum((-2, -1)),
        edge=edge,
        digest=digest,
        success=marks["success"],
        margin=marks["margin"],
        overlap_tick=overlap.argmax(axis=0) + 1,
        event_tick=marks["event_tick"],
        exit_tick=len(overlap) - overlap[::-1].argmax(axis=0),
    )
    np.savez_compressed(path, **fields)
    anyedge = edge.any((0, 2))
    good = np.flatnonzero(anyedge & np.asarray(marks["success"]))
    print(band, key, "edge", int(anyedge.sum()), "examples", good.tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=HERE / ".work")
    p.add_argument("--batches", type=int, default=16)
    a = p.parse_args()
    a.work.mkdir(exist_ok=False, parents=True)
    assert jax.default_backend() == "cpu"
    print("JAX", jax.__version__, "MuJoCo", mujoco.__version__, "CPU", jax.devices())
    start = time.monotonic()
    for band in BANDS:
        record(a.work / f"{band}-demo.npz", band, 20261213, True)
    for i in range(a.batches):
        for band in BANDS:
            record(a.work / f"{band}-{BASE + i}.npz", band, BASE + i, False)
        print(i + 1, round(time.monotonic() - start, 1), "seconds")


if __name__ == "__main__":
    main()
