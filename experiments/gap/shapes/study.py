"""Learn a single shape-invariant correction of a frozen rectangular-gap expert."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from experiments.gap.followup import run
from experiments.gap.fov import study as net
from experiments.gap.run import scene
from zuanfeng import physics, policy, task, vision

from . import geometry as geo


@jax.jit
def trajectories(actor: policy.Params, key: Array) -> tuple[task.Scene, tuple[Array, ...]]:
    """Run the frozen expert for 19 decisions with its original rectangular view.

    Keep each state before the action, the causal history features, the current
    image moments, the updated GRU memory and the command that drove the simulator.
    """
    s = scene(key, 128, True)

    def step(state: tuple, i: Array) -> tuple[tuple, tuple[Array, ...]]:
        x, last, hist = state
        h, prev, older = hist
        v = vision.features(net.sensor(x, s, i))
        obs = policy._inputs(v, physics.angles(x), last)
        u, hp = policy._act(actor, obs, h)
        y, _ = physics.step(x, last, u, s.disturbances[i])
        return (y, u, run.next_history(hp, obs, prev, i)), (
            x,
            run.features(h, prev, older, obs[:, 8:]),
            v,
            hp,
            u,
        )

    state = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), run.empty(actor, 128))
    return s, jax.lax.scan(step, state, jnp.arange(19))[1]


@partial(jax.jit, static_argnums=2)
def measurements(s: task.Scene, x: Array, shape: int) -> Array:
    """Render a new shape at each recorded pose and extract its eight image moments."""

    def measure(i: Array) -> Array:
        rgb = geo.render(
            x[i, :, :3], physics.rotation(x[i]), s.roll, s.half, s.sensor_keys[i], shape
        )
        return vision.features(rgb)

    return jax.lax.map(measure, jnp.arange(len(x)))


def data(
    actor: policy.Params, seed: int, batches: int, shapes: list[int]
) -> tuple[Array, Array, Array, Array]:
    """Pair history and polygon measurements with rectangle moment, GRU and action targets."""
    items = []
    for k in range(batches):
        shape = shapes[k % len(shapes)]
        s, (x, prior, v, h, u) = trajectories(actor, jax.random.fold_in(jax.random.key(seed), k))
        q = measurements(s, x, shape)
        inputs = jnp.concatenate((prior, q), -1)
        items.append((inputs, v, h, u))
    return jax.tree.map(
        lambda *values: jnp.concatenate(values, axis=1).reshape(-1, values[0].shape[-1]), *items
    )


@partial(jax.jit, static_argnames=("shape",))
def fly(
    actor: policy.Params, p: dict[str, Array], key: Array, mode: Array, shape: int
) -> tuple[Array, ...]:
    """Fly the frozen expert and score collisions against the selected physical opening.

    Mode 0 feeds the measured moments directly. Mode 1 adds the learned residual
    when a signal is present. Mode 2 renders a rectangle for a diagnostic baseline.
    """
    s = scene(key, 128, False)

    def step(state: tuple, i: Array) -> tuple[tuple, Array]:
        x, last, hist = state
        h, prev, older = hist
        rgb = geo.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i], shape)
        q = vision.features(rgb)
        side = policy._inputs(q, physics.angles(x), last)[:, 8:]
        corrected = q + net.forward(p, net.inputs(h, prev, older, side, q))
        # Mode 2 gets a simulated rectangular silhouette at the new pose, for diagnosis only.
        canonical = vision.features(net.sensor(x, s, i))
        image = jnp.where(
            mode == 2, canonical, jnp.where((mode == 1) & (q[:, 4:5] > 0.0), corrected, q)
        )
        obs = jnp.concatenate([image, side], -1)
        u, hidden = policy._act(actor, obs, h)
        y, ticks = physics.step(x, last, u, s.disturbances[i])
        return (y, u, run.next_history(hidden, obs, prev, i)), ticks

    state = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), run.empty(actor, 128))
    _, ticks = jax.lax.scan(step, state, jnp.arange(task.N))
    a = geo.assess(ticks, s, shape)
    return a["success"], a["valid"], a["margin"], a["collision"], a["passed"], s.roll


def main() -> None:
    """Train or load moment correctors and compare their closed-loop flights by shape."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[411])
    ap.add_argument(
        "--modes",
        nargs="+",
        default=["v", "h", "vh", "b"],
        choices=["b", "v", "h", "vh", "v3", "v03", "v10", "hidden"],
    )
    ap.add_argument("--shapes", nargs="+", type=int, default=list(range(6)))
    ap.add_argument("--train-batches", type=int, default=48)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--map", type=int, default=904800)
    ap.add_argument("--probe", type=int, default=905820)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--steps", type=int, default=16000)
    args = ap.parse_args()
    assert args.train_batches % len(args.shapes) == 0
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    t = time.monotonic()
    actor = run.teacher()
    # All variants use the same held-out probe, including shapes omitted from training.
    audit = data(actor, args.probe, 12, list(range(6)))
    print("probe", len(audit[0]), round(time.monotonic() - t, 1))
    fit = net.trainer(args.steps, args.batch)
    rows = []
    episodes = {}
    for seed in args.seeds:
        if not args.models:
            bank = data(actor, seed, args.train_batches, args.shapes)
            init = net.initialize(seed, bank[0].mean(0), jnp.maximum(0.02, bank[0].std(0)))
        for name in args.modes:
            tag = f"seed{seed}-{name}"
            if args.models:
                with np.load(args.models / (tag + ".npz")) as f:
                    p = {k: jnp.asarray(v) for k, v in f.items()}
                train_stats = None
            else:
                p, trace = fit(
                    init, actor, bank, jax.random.key(seed + 9300), jnp.array(net.LOSSES[name])
                )
                train_stats = np.asarray(trace).tolist()
                np.savez_compressed(args.out / (tag + ".npz"), **jax.device_get(p))
            probe = np.asarray(net.objective(p, actor, *audit)).tolist()
            print(tag, round(time.monotonic() - t, 1), "probe", probe)
            groups = [(tag, 1)]
            # Neither baseline depends on the learned weights, so evaluate each just once.
            if seed == args.seeds[0] and name == args.modes[0]:
                groups = [("raw", 0), ("privileged", 2), *groups]
            for label, mode in groups:
                counts = []
                for i, kind in enumerate(geo.SHAPES):
                    batches = [
                        fly(actor, p, jax.random.key(args.map + j), jnp.int32(mode), shape=i)
                        for j in range(args.eval_batches)
                    ]
                    flags, valid, margins, collision, passed, roll = [
                        np.concatenate(col) for col in zip(*batches, strict=True)
                    ]
                    np.testing.assert_array_equal(episodes.setdefault("roll", roll), roll)
                    assert valid.all()
                    prefix = kind + "-" + label
                    counts.append(int(flags.sum()))
                    episodes[prefix + "-ok"] = flags
                    episodes[prefix + "-margin"] = margins
                    row = dict(
                        model=label,
                        shape=kind,
                        n=len(flags),
                        success=counts[-1],
                        collisions=int(collision.sum()),
                        passed=int(passed.sum()),
                        margin_mm=float(np.median(margins[np.isfinite(margins)]) * 1000),
                    )
                    if mode == 1:
                        row.update(train=train_stats, probe=probe)
                    rows.append(row)
                print(label, counts, round(time.monotonic() - t, 1))
            (args.out / "results.json").write_text(
                json.dumps(rows, indent=2, allow_nan=False) + "\n"
            )
            np.savez_compressed(args.out / "episodes.npz", **episodes)


if __name__ == "__main__":
    main()
