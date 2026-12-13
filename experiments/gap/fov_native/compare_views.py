"""Check the analytical and native RGB observation pipelines at matched expert poses."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.fov import study
from experiments.gap.fov_native.collect import GROUPS, validate
from experiments.gap.fov_native.native import Reference
from experiments.gap.run import scene
from zuanfeng import physics, task, vision


@jax.jit
def replay(s, commands):
    def step(carry, inputs):
        x, prev = carry
        command, i = inputs
        rgb = study.sensor(x, s, i)
        q, edge, dark = study.crop(rgb, jnp.int32(87))
        nxt, ticks = physics.step(x, prev, command, s.disturbances[i])
        return (nxt, command), (ticks, vision.features(rgb), q, edge | dark, physics.angles(x))

    start = s.initial, jnp.broadcast_to(physics.NEUTRAL, (16, 4))
    ticks, full, crop, gate, angles = jax.lax.scan(step, start, (commands, jnp.arange(task.N)))[1]
    hit, _ = task.geometry(ticks.reshape(-1, 16, ticks.shape[-1]), s.roll, s.half)
    first = jnp.where(hit.any(0), hit.argmax(0) + 1, -1)
    before = jnp.arange(task.N)[:, None] * physics.TICKS + physics.DELAY < first
    return full, crop, gate, angles, before


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", type=Path, default=Path("outputs/roi-native-probe.npz"))
    args = ap.parse_args()
    with np.load(args.probe) as f:
        native = dict(f)
    validate(native, 512)
    actors = [Reference() for _ in range(16)]
    records = []
    for j, key in enumerate(GROUPS["probe"]):
        for actor in actors:
            actor.reset()
        cmds = np.stack([
            [a.step(native["full"][i, 16 * j + k], *native["angles"][i, 16 * j + k], False)
             for k, a in enumerate(actors)] for i in range(task.N)
        ])
        records.append(replay(scene(jax.random.key(key), 16, False), cmds))
    full, crop, gate, angles, before = [
        np.concatenate(rows, axis=1) for rows in zip(*records, strict=True)
    ]
    np.testing.assert_allclose(angles, native["angles"], atol=1e-5)
    stats = dict(max_imu_error=float(np.abs(angles - native["angles"]).max()))
    for name, mask in [
        ("before_overlap", before),
        ("native_triggered", before & native["gate"]),
        ("neither_triggered", before & ~(native["gate"] | gate)),
        ("both_triggered", before & native["gate"] & gate),
    ]:
        result = dict(
            n=int(mask.sum()), native=int(native["gate"][mask].sum()),
            analytic=int(gate[mask].sum()), mismatch=int((gate[mask] != native["gate"][mask]).sum()),
        )
        for kind, reference in [("full", full), ("crop", crop)]:
            error = reference[mask].astype(float) - native[kind][mask]
            result[kind + "_rmse"] = float(np.sqrt((error * error).mean()))
        stats[name] = result
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
