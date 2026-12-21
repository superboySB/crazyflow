"""Share one rendered view while independent recurrent policies vote by action mean."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from flight import actor, camera, shapes, sim
from zuanfeng import physics as ph
from zuanfeng import policy, task, vision

from . import filters, report, spatial, suite

type _State = tuple[Array, Array]


def load(paths: list[Path]) -> policy.Params:
    """Check each actor against its own exported sequence and stack model parameters."""
    if len(paths) not in (5, 10):
        raise ValueError("Expected five or ten identically shaped controllers")
    return jax.tree.map(lambda *x: jnp.stack(x), *[actor.load(path) for path in paths])


def step(p: policy.Params, rgb: Array, rp: Array, state: _State | None) -> tuple[Array, _State]:
    """Use one image, independent GRU histories, and the mean of bounded physical commands."""
    if state is None:
        state = (
            jnp.broadcast_to(ph.NEUTRAL, (len(rgb), 4)),
            jnp.zeros((p["project.weight"].shape[0], len(rgb), 64)),
        )
    previous, h = state
    x = policy._inputs(vision.features(rgb), rp, previous)
    x = jnp.concatenate((x, camera.thumbnail(rgb).reshape(len(rgb), -1) / 255.0), -1)
    if spatial.enabled(p):
        x = jnp.concatenate(
            (x, spatial.features(rgb, rp, body=spatial.has_body(p), bank=filters.enabled(p))), -1
        )
    commands, h = jax.vmap(actor.predict, in_axes=(0, None, 0))(p, x, h)
    u = commands.mean(0)
    return u, (u, h)


@jax.jit
def fly(p: policy.Params, key: Array, plans: dict[str, Array], domain: float) -> dict[str, Array]:
    """Re-render feedback and score at all 150 Hz samples after applying consensus commands."""
    b = len(plans["pos"])
    scene, outline, _ = sim.setup(key, b, plans, domain)

    def body(carry: tuple[Array, _State], i: Array) -> tuple[tuple[Array, _State], Array]:
        x, state = carry
        rgb = camera.render_led(
            x[:, :3],
            ph.rotation(x),
            scene.roll,
            outline[2],
            scene.sensor_keys[i],
            outline[3],
            plans.get("disc"),
            plans.get("to_gate"),
        )
        u, new = step(p, rgb, ph.angles(x), state)
        x, ticks = ph.step(x, state[0], u, scene.disturbances[i])
        return (x, new), ticks

    init = (jnp.broadcast_to(ph.NEUTRAL, (b, 4)), jnp.zeros((p["project.weight"].shape[0], b, 64)))
    _, ticks = jax.lax.scan(body, (scene.initial, init), jnp.arange(task.N))
    return shapes.score(
        ticks.reshape(-1, b, 17), scene.roll, outline, plans.get("disc"), plans.get("to_gate")
    )


def main() -> None:
    """Run paired nominal and high-disturbance trials from release or training checkpoints."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("outputs"))
    p.add_argument("--release", type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/osjg/vote"))
    p.add_argument("--methods", nargs="+", choices=report.ENSEMBLES, default=report.ENSEMBLES)
    p.add_argument("--splits", nargs="+", choices=report.SPLITS, default=report.SPLITS)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    models = {}
    for name in args.methods:
        paths = [
            args.release / f"{name}-{seed}.npz"
            if args.release
            else report.weights(args.data, name, seed)
            for seed in report.SEEDS
        ]
        models[name] = (load(paths), np.array([report.digest(f) for f in paths]))
    for split in args.splits:
        file = suite.scenario_file(args.data, split)
        with np.load(file) as f:
            ids = f["sample_id"]
            shape_seed = int(f["shape_seed"]) if "shape_seed" in f else -1
        plans = jax.device_put(sim.load_plans(file, 2048))
        seed = report.ENVIRONMENT.get(split, 403)
        for name, (net, sha) in models.items():
            for domain in report.DOMAIN:
                batches = []
                for i in range(0, 2048, 256):
                    key = jax.random.fold_in(jax.random.key(seed), i)
                    batch = jax.tree.map(lambda v: v[i : i + 256], plans)
                    batches.append(jax.device_get(fly(net, key, batch, domain)))
                data = jax.tree.map(lambda *x: np.concatenate(x), *batches)
                target = args.out / f"{name}-{split}-{domain}.npz"
                np.savez_compressed(
                    target,
                    **data,
                    sample_id=ids,
                    shape_seed=shape_seed,
                    seed=seed,
                    domain=domain,
                    sha256=sha,
                )
                print(target, int(data["success"].sum()), len(ids), flush=True)


if __name__ == "__main__":
    main()
