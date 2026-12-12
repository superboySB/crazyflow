"""Fresh scenes with i.i.d. packet loss, periodic loss, and clean sensor controls."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap import dropout
from zuanfeng import physics, policy, task, vision

from . import run


@jax.jit
def evaluate(actor, p, norm, key, protocol, hold):
    s = run.scene(key, 128, False)
    dkey = jax.random.split(key, 3)[1]
    periodic = dropout.missing_frames(dkey, 128)
    random = jax.random.bernoulli(dkey, 0.2, periodic.shape).at[0].set(False)
    missing = jnp.where(protocol == 1, periodic, random & (protocol == 2))

    def step(carry, i):
        x, last, hist = carry
        h, prev, older = hist
        rgb = vision.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i])
        # Redact every missing observation before either policy receives it.
        visual = jnp.where(missing[i, :, None], jnp.nan, vision.features(rgb))
        obs = policy._inputs(visual, physics.angles(x), last)
        predicted = run.estimate(p, norm, h, prev, older, obs[:, 8:])
        imputed = jnp.where(hold, prev[:, :8], predicted)
        obs = obs.at[:, :8].set(jnp.where(missing[i, :, None], imputed, visual))
        action, h = policy._act(actor, obs, h)
        y, ticks = physics.step(x, last, action, s.disturbances[i])
        return (y, action, run.next_history(h, obs, prev, i)), (ticks, visual)

    init = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), run.empty(actor, 128))
    _, (ticks, visual) = jax.lax.scan(step, init, jnp.arange(task.N))
    result = task.assess(ticks, s)
    route = policy.deploy.route_index(
        visual[0], physics.angles(s.initial), jnp.array([35.0, 50.0, 59.0]), jnp
    )
    return result["success"], result["margin"], missing.sum(0), result["valid"], route


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--controls", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--eval-seed", type=int, default=242821)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(911, 917)))
    ap.add_argument(
        "--modes", nargs="+", default=["weight0", "weight10", "image1", "image10", "noaction"]
    )
    args = ap.parse_args()
    actor = run.teacher()
    args.output.mkdir(exist_ok=False, parents=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    np.testing.assert_array_equal(policy.load_policy(run.SOURCE)["thresholds"], [35, 50, 59])
    rows, records = [], {}
    for protocol, name in enumerate(("clean", "periodic", "iid")):
        for seed in args.seeds:
            for mode in ["hold", *args.modes]:
                if mode == "hold" and seed != args.seeds[0]:
                    continue
                folder = (
                    args.models if mode.startswith("weight") or mode == "hold" else args.controls
                )
                p, norm = run.load(
                    folder / f"seed{seed}-{'weight0' if mode == 'hold' else mode}.npz"
                )
                batches = [
                    evaluate(
                        actor,
                        p,
                        norm,
                        jax.random.key(args.eval_seed + i),
                        jnp.int32(protocol),
                        jnp.bool_(mode == "hold"),
                    )
                    for i in range(args.eval_batches)
                ]
                flags, margins, drops, valid, routes = [np.concatenate(v) for v in zip(*batches)]
                assert (routes == 3).all() and valid.all()
                if mode == "hold":
                    counts = drops
                    if name == "clean":
                        clean = flags
                np.testing.assert_array_equal(counts, drops)
                if name == "clean":
                    np.testing.assert_array_equal(flags, clean)
                key = f"{name}-seed{seed}-{mode}"
                records[key] = flags
                row = dict(
                    protocol=name,
                    n=len(flags),
                    seed=seed,
                    mode=mode,
                    success=int(flags.sum()),
                    drops=int(drops.sum()),
                    valid=int(valid.sum()),
                    expert3=int((routes == 3).sum()),
                    median_mm=float(np.median(margins) * 1000),
                )
                rows.append(row)
                print(json.dumps(row))
        (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
        np.savez_compressed(args.output / "episodes.npz", **records)


if __name__ == "__main__":
    main()
