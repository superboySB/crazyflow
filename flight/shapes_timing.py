"""Synchronized end-to-end controller latency with equal device-resident camera frames."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from zuanfeng import physics as ph
from zuanfeng import task

from . import actor, camera, cem, sim


def stream(batch: int) -> list[tuple[Array, Array, Array, Array]]:
    """Record one fixed pilot episode per batch member outside the timed region."""
    plans = jax.tree.map(jnp.asarray, sim.load_plans("trajectory/data/pilot.npz", batch))
    key = jax.random.key(1541)
    scene, outline, _ = sim.setup(key, batch, plans, 0.25)

    def render(
        carry: tuple[Array, Array], i: Array
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        x, prev = carry
        rgb = camera.render_led(
            x[:, :3], ph.rotation(x), scene.roll, outline[2], scene.sensor_keys[i], outline[3]
        )
        action = sim.track(plans, x, i)
        y, _ = ph.step(x, prev, action, scene.disturbances[i])
        return (y, action), (rgb, ph.angles(x))

    init = scene.initial, jnp.broadcast_to(ph.NEUTRAL, (batch, 4))
    rgb, rp = jax.lax.scan(render, init, jnp.arange(task.N))[1]
    return jax.block_until_ready(
        [(rgb[i], rp[i], jnp.array(i), jax.random.fold_in(key, i)) for i in range(task.N)]
    )


def measure(paths: dict[str, Path], batch: int, repeats: int, seed: int) -> dict:
    """Interleave warmed-up controllers and synchronize every action and next state."""
    from gap_jepa import actor as student

    bank = {"bc": actor, "jepa": student, "cem": cem}
    if "crop" in paths:
        bank["crop"] = student
    evaluate = {k: jax.jit(v.step) for k, v in bank.items()}
    params = {k: bank[k].load(path) for k, path in paths.items()}
    frames = stream(batch)
    init = (jnp.broadcast_to(ph.NEUTRAL, (batch, 4)), jnp.zeros((batch, 64)))
    rng = np.random.default_rng(seed)
    records = {k: [] for k in bank}
    for r in range(-3, repeats):
        state = {k: init for k in bank}
        for rgb, rp, i, key in frames:
            for name in rng.permutation(tuple(bank)):
                feed = (params[name], rgb, rp, state[name])
                if name == "cem":
                    feed = (*feed, i, key)
                run = evaluate[name]
                start = perf_counter_ns()
                _, state[name] = jax.block_until_ready(run(*feed))
                elapsed = (perf_counter_ns() - start) / 1000
                if r >= 0:
                    records[name].append(elapsed)
    return {
        name: {
            "samples": len(times),
            "median_us": float(np.median(times)),
            "p95_us": float(np.percentile(times, 95)),
            "actions_per_s": batch * 1.0e6 / float(np.mean(times)),
        }
        for name, times in records.items()
    }


def main() -> None:
    """Measure one representative weight per method on the same device and simulation stream."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bc", type=Path, default=Path("outputs/gc-rgb-nohist-long/bc-61.npz"))
    p.add_argument("--jepa", type=Path, required=True)
    p.add_argument("--cem", type=Path, default=Path("outputs/shapes/cem/cem-61.npz"))
    p.add_argument("--crop", type=Path, help="Optional additional roll-corrected actor")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 256])
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    paths = {"bc": args.bc, "jepa": args.jepa, "cem": args.cem}
    if args.crop is not None:
        paths["crop"] = args.crop
    result = dict(
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()},
        seed=7181,
        warmup=96,
        repeats=args.repeats,
    )
    for b in args.batches:
        result[f"batch_{b}"] = measure(paths, b, args.repeats, 7181)
        print(b, result[f"batch_{b}"], flush=True)
    for k, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != result["sha256"][k]:
            raise RuntimeError(f"Checkpoint changed during timing: {path}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
