"""Batch-one JAX controller latency. No plant, rendering, PX4 or asynchronous overlap."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import jax
import jax.numpy as j
import numpy as np

from . import official, plant
from .evaluate import read
from .reference import eight
from .tune import load_gains


def time_steps(fn, carry, inputs, warmup):
    call = jax.jit(fn)
    us = []
    for i, x in enumerate(inputs):
        t = perf_counter_ns()
        carry, out = jax.block_until_ready(call(carry, x))
        dt = perf_counter_ns() - t
        if i >= warmup:
            us.append(dt / 1000)
    return dict(
        zip(
            ["median_us", "p95_us", "p99_us", "max_us"],
            np.percentile(us, [50, 95, 99, 100]).tolist(),
            strict=True,
        )
    )


def run(out, weights, samples, warmup):
    p, c = plant.load()
    path = weights / "traces.npz"
    with np.load(path) as z:
        # Reuse the same input sequence, including the reference, for all controllers.
        pos, quat, rpm = [z[k][0, 0].copy() for k in ("pos", "quat", "rpm")]
    v = np.gradient(pos, 0.01, axis=0)
    from scipy.spatial.transform import Rotation

    r = Rotation.from_quat(quat)
    omega = (r[:-1].inv() * r[1:]).as_rotvec() / 0.01
    omega = np.concatenate((omega, omega[-1:])).astype(np.float32)
    ref = np.asarray(eight(j.arange(len(pos)) * 0.01))
    seq = [
        (
            plant.Body(*(j.asarray(a[i : i + 1]) for a in (pos, quat, v, omega, rpm))),
            j.asarray(ref[i : i + 1]),
        )
        for i in range(600, len(pos))
    ]
    jax.block_until_ready(seq)
    observations = [seq[i % len(seq)] for i in range(warmup + samples)]
    stats = {}
    for name, w in (
        ("RAPTOR", official.load_weights()),
        ("JAX BPTT", read(weights / "selected.npz")),
    ):

        def neural(state, data):
            x, ref = data
            state, u = official.step(
                w, state, x.pos, plant.attitude(x), x.vel, x.omega, ref[:, :3], ref[:, 3:], 0.0
            )
            return state, plant.rpm(p, u)

        stats[name] = time_steps(neural, official.reset(w, 1), observations, warmup)
    for name, gains in (("CTBR", None), ("CTBR tuned", load_gains(weights / "ctbr/best.json"))):

        def cascade(state, data):
            x, ref = data
            cmd = plant.ctbr(p, x, ref, gains)
            u, state = plant.mix(c, state, x, cmd, 500)
            return state, j.clip(u, *plant.limits(p))

        z = j.zeros((1, 3))
        _, initial = plant.initial(p, z, z)
        stats[name] = time_steps(cascade, initial, observations, warmup)
    cpu = next(
        (
            v.split(":", 1)[1].strip()
            for v in Path("/proc/cpuinfo").read_text().splitlines()
            if v.startswith("model name")
        ),
        platform.machine(),
    )
    report = dict(
        device=str(jax.devices()[0]),
        cpu=cpu,
        jax=jax.__version__,
        warmup=warmup,
        samples=samples,
        batch=1,
        methods=stats,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out", type=Path, default=Path("outputs/timing.json"))
    arg.add_argument("--weights", type=Path, default=Path("release"))
    arg.add_argument("--samples", type=int, default=5000)
    arg.add_argument("--warmup", type=int, default=300)
    a = arg.parse_args()
    run(a.out, a.weights, a.samples, a.warmup)
