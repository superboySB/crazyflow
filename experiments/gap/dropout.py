"""Check paired 25 Hz and 20 Hz video on full first-frame-routed attitude bundles."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from experiments.gap.run import SOURCE, scene
from zuanfeng import physics, policy, task, vision

Flight = tuple[Array, Array, Array, Array]


def missing_frames(key: Array, batch: int) -> Array:
    """Always observe frame 0, then hold one sample per five decisions at a random phase."""
    phase = jax.random.randint(key, (batch,), 0, 5)
    i = jnp.arange(task.N)[:, None]
    return (i > 0) & ((i - 1) % 5 == phase)


def fly(actor: policy.Params, s: task.Scene, missing: Array) -> tuple[Array, Array]:
    """Hold only the image features, updating roll, pitch, actions, and memory every tick."""
    batch = len(s.initial)

    def step(carry: Flight, i: Array) -> tuple[Flight, Array]:
        x, last, memory, held = carry
        image = vision.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i])
        observed = jnp.where(missing[i, :, None], held, vision.features(image))
        action, memory = policy.visual_step(actor, observed, physics.angles(x), last, memory)
        y, ticks = physics.step(x, last, action, s.disturbances[i])
        return (y, action, memory, observed), ticks

    init = (
        s.initial,
        jnp.broadcast_to(physics.NEUTRAL, (batch, 4)),
        policy.empty_history(actor, batch),
        jnp.zeros((batch, 8)),
    )
    (_, _, memory, _), ticks = jax.lax.scan(step, init, jnp.arange(task.N))
    return ticks, memory[:, -1].astype(jnp.int32) - 1


@jax.jit
def evaluate(actor: policy.Params, key: Array, hold: Array) -> tuple[Array, Array, Array, Array]:
    """Reuse the same physical and sensor randomness under the two camera schedules."""
    s = scene(key, 128, False)
    mask = missing_frames(jax.random.split(key, 3)[1], 128) & hold
    ticks, experts = fly(actor, s, mask)
    result = task.assess(ticks, s)
    return result["success"], experts, mask.sum(), result["margin"]


def main() -> None:
    """Assess every saved training seed and weight, respecting the original route thresholds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-seed", type=int, default=732115)
    parser.add_argument("--eval-batches", type=int, default=32)
    args = parser.parse_args()
    cfg = json.loads((args.runs / "config.json").read_text())
    original = policy.load_policy(SOURCE)
    args.output.mkdir(parents=True, exist_ok=False)
    all_routes = None
    rows = []
    for seed in cfg["seeds"]:
        baseline = {}
        for weight in cfg["weights"]:
            tag = f"seed{seed}-weight{weight:g}"
            expert = policy.load_policy(args.runs / f"{tag}.npz")
            actor = {**original, **{"expert3_" + k: v for k, v in expert.items()}}
            policy.deploy.validate_bundle(actor)
            for hold in (False, True):
                batches = [
                    jax.device_get(
                        evaluate(actor, jax.random.key(args.eval_seed + k), jnp.bool_(hold))
                    )
                    for k in range(args.eval_batches)
                ]
                flags, routes, counts, margins = zip(*batches, strict=True)
                margins = np.concatenate(margins)
                overlaps = np.isfinite(margins)
                flags = np.concatenate(flags)
                routes = np.concatenate(routes)
                if all_routes is None:
                    all_routes = routes
                np.testing.assert_array_equal(routes, all_routes)
                if weight == 0.0:
                    baseline[hold] = flags
                ref = baseline[hold]
                row = dict(
                    seed=seed,
                    weight=weight,
                    hold=hold,
                    n=int(flags.size),
                    successes=int(flags.sum()),
                    wins=int((flags & ~ref).sum()),
                    losses=int((ref & ~flags).sum()),
                    missed_frames=int(sum(counts)),
                    wall_overlap=int(overlaps.sum()),
                    median_clearance_mm=float(np.median(margins[overlaps]) * 1000)
                    if overlaps.any()
                    else None,
                )
                rows.append(row)
                print(json.dumps(row))
                np.save(args.output / f"{tag}-hold{int(hold)}.npy", flags)
    result = dict(
        eval_seed=args.eval_seed,
        eval_batches=args.eval_batches,
        batch=128,
        routes=np.bincount(all_routes, minlength=4).tolist(),
        rows=rows,
    )
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
