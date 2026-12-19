"""Collect instrumented trajectories with randomized action excitation for a visual world model."""

import argparse
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from zuanfeng import physics as ph
from zuanfeng import policy, task, vision

from . import camera, sim


def collect(
    key: Array, plans: dict[str, Array], *, size: int, magnitude: float
) -> dict[str, Array]:
    """Random holds reveal delayed counterfactual effects independent of pilot command."""
    scene, outline, _ = sim.setup(key, size, plans, 0.25)
    perturb = jax.random.normal(jax.random.fold_in(key, 5001), (8, size, 4))
    perturb *= magnitude * jnp.array([0.086, 0.065, 0.0, 0.042])

    def step(carry: tuple[Array, Array], i: Array) -> tuple[tuple[Array, Array], dict[str, Array]]:
        x, previous = carry
        rgb = camera.render_led(
            x[:, :3], ph.rotation(x), scene.roll, outline[2], scene.sensor_keys[i], outline[3]
        )
        obs = policy._inputs(vision.features(rgb), ph.angles(x), previous)
        plan = sim.track(plans, x, i)
        u = jnp.clip(
            plan + perturb[i // 4],
            policy.OFFSET - policy.WIDE_SCALE,
            policy.OFFSET + policy.WIDE_SCALE,
        )
        y, _ = ph.step(x, previous, u, scene.disturbances[i])
        return (y, u), dict(x=obs, thumb=camera.thumbnail(rgb), xyz=y[:, :3], action=u, plan=plan)

    start = (scene.initial, jnp.broadcast_to(ph.NEUTRAL, (size, 4)))
    return jax.tree.map(
        lambda x: x.swapaxes(0, 1), jax.lax.scan(step, start, jnp.arange(task.N))[1]
    )


def main() -> None:
    """All positions are training labels only, absent from the controller input."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("outputs/shapes"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run = jax.jit(partial(collect, size=256))
    for tag, n, seed, noise in [
        ("pilot", 1024, 402, 0.0),
        ("jitter-pilot", 1024, 402, 1.0),
        ("clean", 8192, 401, 0.0),
        ("jitter", 8192, 401, 1.0),
    ]:
        path = args.source / ("pilot.npz" if n == 1024 else "flights.npz")
        plans = sim.load_plans(path, n)
        rows = []
        for i in range(0, n, 256):
            key = jax.random.fold_in(jax.random.key(seed), i)
            rows.append(
                jax.device_get(
                    run(key, jax.tree.map(lambda x: x[i : i + 256], plans), magnitude=noise)
                )
            )
        data = jax.tree.map(lambda *x: np.concatenate(x), *rows)
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("Non-finite flight data")
        np.savez(args.out / f"{tag}.npz", **data)
        print(tag, n, seed, noise, data["xyz"].std((0, 1)), flush=True)


if __name__ == "__main__":
    main()
