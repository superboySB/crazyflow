"""Countercheck 50 Hz task events at the true 2 ms Crazyflow integration points."""

import json

import jax
import jax.numpy as jnp
import numpy as np

from . import episode, report, task


def extra_events(scene, old, state, tick, positions):
    """Compute the same geometric flags with analytic ball positions at every substep."""
    fire = (scene.throws == tick)[..., None]
    start, velocity = task.launch(scene, state.pos, state.vel)
    p = jnp.where(fire, start, old.pos)
    v = jnp.where(fire, velocity, old.vel)
    time = (jnp.arange(1, len(positions) + 1) * task.DT / len(positions))[:, None, None, None]
    xyz = p[None] + v[None] * time + 0.5 * time**2 * jnp.array([0.0, 0.0, -task.GRAVITY])
    xyz = xyz.at[..., 2].set(jnp.maximum(task.RADIUS, xyz[..., 2]))

    def inspect(p, b):
        pairs = task.pairs(p) + jnp.eye(p.shape[1])[None]
        return jnp.stack(
            [
                jnp.any(
                    task.vector_norm(p[:, :, None, :2] - scene.columns[:, None]) < task.RADIUS,
                    axis=(1, 2),
                ),
                jnp.any(task.vector_norm(p[:, :, None] - b[:, None]) < task.RADIUS, axis=(1, 2)),
                (pairs < task.RADIUS).any((1, 2)),
                ((p[..., 2] < 0.2) | (p[..., 2] > 2.8)).any(1),
            ],
            axis=-1,
        )

    return jax.vmap(inspect)(positions, xyz).any(0)


def audit(args, tables):
    """Count extra 500 Hz contacts on otherwise successful 50 Hz flights."""
    mixed = report.test_scene("mixed", args.count)
    dense = report.test_scene("dense", args.count)
    scenes = {
        "mixed": mixed,
        "dense": dense,
        "fastest": dense._replace(velocity=dense.velocity * 2),
    }
    args.output.mkdir(exist_ok=True, parents=True)

    @jax.jit
    def check(actor, scene):
        m, flags = episode.rollout(
            actor, tables, jax.random.key(0), scene, "triangle", "resolution"
        )
        return m["success"], flags.any(0)

    for name in ("full", "mabptt"):
        if name not in args.groups:
            continue
        rows = []
        for seed in args.seeds:
            actor, plant, sensor, _, meta = report.load_run(args.root, name, seed, tables)
            if list(plant) != list(tables) or sensor != "full":
                raise ValueError("For custom weights supply matching vehicle and controller tables")
            cases = {}
            for key, world in scenes.items():
                passed, hits = jax.device_get(check(actor, world))
                kept = passed & ~hits.any(-1)
                lost = passed & ~kept
                row = dict(
                    standard=int(passed.sum()),
                    fine=int(kept.sum()),
                    extra=np.flatnonzero(lost).tolist(),
                    flags=hits[lost].sum(0).tolist(),
                )
                cases[key] = row
                print(name, seed, key, row["standard"], row["fine"], row["flags"], flush=True)
            rows.append(dict(seed=seed, step=meta["step"], cases=cases))
        path = args.output / f"resolution-{name}.json"
        path.write_text(json.dumps(dict(count=args.count, rows=rows), indent=2) + "\n")
