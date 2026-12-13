"""Change the initial physical pitch, keeping the same scene, velocity, wind and camera."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap.followup.run import load
from zuanfeng import policy, task

from .flight import BANDS, BATCH, HERE, MODEL, SEED, WEIGHTS, first, fly, pack

PITCHES = (0, -1, 1, -2, 2, -5, 5, -10, 10, -15, 15, -25, 25, -35, 35, -40, 40, -45, 45, -50, 50)


def pitch_flights(data: dict, pitch: int, key: int) -> dict:
    """Record first-frame visibility, timing, recovery and actual expert selection."""
    assert data["valid"].all()
    sensors = data["sensor"]
    clipped = sensors[..., 0]
    dark = sensors[..., 4]
    before = ~sensors[..., 5]
    partial = clipped & ~dark & before
    full = ~clipped & ~dark & before
    first_frame = first(partial)
    after = (np.arange(task.N)[:, None] > first_frame) & (first_frame >= 0)
    return dict(
        seed=np.full(BATCH, key, np.int32),
        initial=np.full(BATCH, pitch, np.int8),
        success=data["success"],
        route=data["route"].astype(np.int8),
        overlap=first(data["overlap"], 1),
        hit=first(data["hit"], 1),
        ground=first(data["ground"], 1),
        passed=data["passed"],
        partial=pack(partial),
        full=pack(full),
        dark=pack(before & dark),
        recovered=first(full & after),
    )


def main() -> None:
    """Run shared batches with only initial pitch changed."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=HERE / "work")
    p.add_argument("--batches", type=int, default=8)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    actor = policy.load_policy(MODEL)
    params = load(WEIGHTS / "seed911-weight10.npz")
    for band, (lo, hi) in BANDS.items():

        @jax.jit
        def draw(key: jax.Array) -> task.Scene:
            return task.sample(key, BATCH, min_roll=lo, max_roll=hi)

        groups = []
        for j in range(args.batches):
            key = SEED + j
            s = draw(jax.random.key(key))
            for angle in PITCHES:
                rad = np.deg2rad(angle) / 2
                initial = s.initial.at[:, 3:7].set(
                    jnp.asarray([0.0, np.sin(rad), 0.0, np.cos(rad)], dtype=jnp.float32)
                )
                result = jax.device_get(
                    fly(actor, *params, s._replace(initial=initial), jnp.asarray(0))
                )
                groups.append(pitch_flights(result, angle, key))
            print(band, key, flush=True)
        records = {k: np.concatenate([r[k] for r in groups]) for k in groups[0]}
        with (args.output / f"pitch_{band}.npz").open("xb") as f:
            np.savez_compressed(f, **records)


if __name__ == "__main__":
    main()
