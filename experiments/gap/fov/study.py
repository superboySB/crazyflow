"""Per-flight fixed field of view, no packet erasure, unchanged steering and physics."""

import argparse
import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from experiments.gap.followup import run
from experiments.gap.run import scene
from zuanfeng import physics, policy, task, vision

HERE = Path(__file__).resolve().parent
# The first three weights apply to action, image moment and hidden state errors.
# The optional fourth weight applies to action errors over three future decisions.
LOSSES = {
    "b": (1.0, 0.0, 0.0),
    "v": (1.0, 1.0, 0.0),
    "h": (1.0, 0.0, 10.0),
    "vh": (1.0, 1.0, 10.0),
    "v03": (1.0, 0.3, 0.0),
    "h1": (1.0, 0.0, 1.0),
    "hidden": (0.0, 0.0, 10.0),
    "v3": (1.0, 3.0, 0.0),
    "v10": (1.0, 10.0, 0.0),
    "b4": (1.0, 0.0, 0.0, 1.0),
    "v4": (1.0, 1.0, 0.0, 1.0),
    "h4": (1.0, 0.0, 10.0, 1.0),
    "vh4": (1.0, 1.0, 10.0, 1.0),
}


def crop(rgb: Array, width: Array) -> tuple[Array, Array, Array]:
    """Return eight image moments, an edge-contact flag and a dark-frame flag.

    Widths are pixel counts on the 80 by 60 grid with a 4:3 aspect ratio.
    Code 87 selects the 87 by 58 degree angular window. Masking in place on
    the original grid preserves the camera intrinsics for both conventions.
    """
    r = width.reshape((-1, 1, 1))
    x = jnp.abs(jnp.arange(80)[None, None, :] - 39.5)
    y = jnp.abs(jnp.arange(60)[None, :, None] - 29.5)
    fx = 40 / np.tan(np.deg2rad(60))
    rx = jnp.where(r == 87, fx * np.tan(np.deg2rad(43.5)), r / 2)
    ry = jnp.where(r == 87, fx * np.tan(np.deg2rad(29)), 3 * r / 8)
    roi = (x < rx) & (y < ry)
    edge = (x >= rx - 1) | (y >= ry - 1)
    observed = jnp.where(roi[..., None], rgb, 0.0)
    blue = observed[..., 2]
    touch = (edge & (blue > 0.10)).any((1, 2))
    blank = (blue <= 0.03).all((1, 2))
    return vision.features(observed), touch, blank


def inputs(h: Array, prev: Array, older: Array, side: Array, q: Array) -> Array:
    """Append eight current moments to the 120 history, attitude and command features."""
    return jnp.concatenate((run.features(h, prev, older, side), q), axis=-1)


def forward(p: dict[str, Array], x: Array) -> Array:
    """Normalize the features and predict an additive correction to the eight moments."""
    x = (x - p["mean"]) / p["scale"]
    for i in range(3):
        x = x @ p[f"w{i}"] + p[f"b{i}"]
        if i < 2:
            x = jax.nn.silu(x)
    return x


def initialize(seed: int, mean: Array, scale: Array) -> dict[str, Array]:
    """Initialize three dense layers and retain fixed training-set normalization."""
    k = jax.random.split(jax.random.key(seed + 3300), 3)
    p = {"mean": mean, "scale": scale}
    for i, n in enumerate((128, 128, 8)):
        p[f"w{i}"] = jax.random.normal(k[i], (128, n)) * ((0.04 if i == 2 else 1.2) / 128**0.5)
        p[f"b{i}"] = jnp.zeros(n)
    return p


def sensor(x: Array, s: task.Scene, i: Array) -> Array:
    """Render the full 120-degree horizontal view at the current decision time."""
    return vision.render(x[:, :3], physics.rotation(x), s.roll, s.half, s.sensor_keys[i])


@partial(jax.jit, static_argnames=("d455",))
def collect(actor: policy.Params, key: Array, d455: bool = False) -> tuple[Array, ...]:
    """Pair cropped measurements with full-view expert targets over 20 decisions.

    Each of the 128 flights has a fixed field of view. The expert supplies
    the history and executed actions. Only the current measurement is cropped
    when building a sample for the corrector.
    """
    world, aperture = jax.random.split(key)
    s = scene(world, 128, True)
    widths = (
        jnp.full((128,), 87)
        if d455
        else jax.random.choice(aperture, jnp.array([24, 32, 40, 48, 56, 80]), (128,))
    )

    def step(state: tuple, i: Array) -> tuple[tuple, tuple[Array, ...]]:
        x, last, hist = state
        h, prev, older = hist
        rgb = sensor(x, s, i)
        truth = vision.features(rgb)
        obs = policy._inputs(truth, physics.angles(x), last)
        u, hidden = policy._act(actor, obs, h)
        q, touch, blank = crop(rgb, widths)
        z = inputs(h, prev, older, obs[:, 8:], q)
        y, _ = physics.step(x, last, u, s.disturbances[i])
        return (y, u, run.next_history(hidden, obs, prev, i)), (
            z,
            truth,
            hidden,
            u,
            (touch | blank) & (i > 0),
        )

    state = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), run.empty(actor, 128))
    return jax.lax.scan(step, state, jnp.arange(20))[1]


def data(
    actor: policy.Params, key: int, batches: int, long: bool = False, d455: bool = False
) -> tuple[Array, ...]:
    """Select noninitial edge or dark samples, optionally adding future teacher labels."""
    rows = [
        collect(actor, jax.random.fold_in(jax.random.key(key), i), d455) for i in range(batches)
    ]
    *features, gate = [np.concatenate(v, 1) for v in zip(*rows, strict=True)]
    if long:
        # Teacher replay beyond the first corrected action uses only supervised labels.
        z, truth, _, u = features
        inp = np.concatenate((truth, z[:, :, 112:114]), -1)
        ix = np.arange(len(z))[:, None] + np.array([1, 2, 3])
        valid = ix < len(z)
        ix = np.minimum(ix, len(z) - 1)
        features.extend(
            [
                inp[ix].swapaxes(1, 2),
                u[ix].swapaxes(1, 2),
                np.broadcast_to(valid[:, None], gate.shape + (3,)),
            ]
        )
    return tuple(jnp.asarray(x[gate]) for x in features)


def objective(
    params: dict[str, Array],
    actor: policy.Params,
    x: Array,
    truth: Array,
    hidden: Array,
    u: Array,
    *future: Array,
) -> Array:
    """Measure errors against expert commands, full-view moments and updated GRU states.

    Optional replay uses future teacher measurements and attitudes while carrying
    forward the corrected memory and commands. The validity mask excludes any
    step beyond the recorded sequence from the extra action error.
    """
    # Extract the scaled attitude and previous command from the feature vector.
    side = jnp.concatenate([x[:, 112:114], x[:, 116:120]], -1)
    q = x[:, 120:] + forward(params, x)
    cmd, memory = policy._act(actor, jnp.concatenate([q, side], -1), x[:, :96])
    values = [
        jnp.mean(((cmd - u) / policy.ACRO_SCALE) ** 2),
        jnp.mean((q - truth) ** 2),
        jnp.mean((memory - hidden) ** 2),
    ]
    if future:
        next_obs, targets, valid = future
        extra = 0.0
        for i in range(3):
            next_x = jnp.concatenate((next_obs[:, i], 3 * (cmd - physics.NEUTRAL)), -1)
            cmd, memory = policy._act(actor, next_x, memory)
            diff = jnp.mean(((cmd - targets[:, i]) / policy.ACRO_SCALE) ** 2, -1)
            extra += jnp.mean(jnp.where(valid[:, i], diff, 0.0))
        values.append(extra)
    return jnp.stack(values)


def trainer(steps: int, batch: int) -> Callable:
    """Build a compiled fit function that updates the corrector and freezes the expert."""
    opt = optax.adam(optax.cosine_decay_schedule(0.002, steps, alpha=0.05))

    @jax.jit
    def fit(
        init: dict[str, Array],
        actor: policy.Params,
        rows: tuple[Array, ...],
        key: Array,
        coeff: Array,
    ) -> tuple[dict[str, Array], Array]:
        fixed = {k: init[k] for k in ("mean", "scale")}
        trainable = {k: v for k, v in init.items() if k not in fixed}

        def step(carry: tuple, i: Array) -> tuple[tuple, Array]:
            p, state = carry
            idx = jax.random.randint(jax.random.fold_in(key, i), (batch,), 0, len(rows[0]))
            sample = [x[idx] for x in rows]

            def loss(model: dict[str, Array]) -> tuple[Array, Array]:
                metrics = objective({**fixed, **model}, actor, *sample)
                return metrics @ coeff, metrics

            (_, metrics), grad = jax.value_and_grad(loss, has_aux=True)(p)
            update, state = opt.update(grad, state, p)
            return (optax.apply_updates(p, update), state), metrics

        (p, _), metrics = jax.lax.scan(step, (trainable, opt.init(trainable)), jnp.arange(steps))
        return {**fixed, **p}, metrics[-100:].mean(0)

    return fit


@jax.jit
def fly(
    actor: policy.Params,
    old: dict[str, Array],
    norm: tuple[Array, Array],
    p: dict[str, Array],
    key: Array,
    width: Array,
    mode: Array,
) -> dict[str, Array]:
    """Evaluate 128 closed-loop flights and count early edge and dark observations.

    Mode 0 always uses the measurement. After the first decision, mode 1 can
    substitute a prediction from history and mode 2 can correct the measurement.
    Both interventions require a bright border or a dark image.
    """
    s = scene(key, 128, False)

    def step(state: tuple, i: Array) -> tuple[tuple, tuple[Array, ...]]:
        x, last, hist = state
        h, prev, older = hist
        q, touch, blank = crop(sensor(x, s, i), width)
        gate = (i > 0) & (touch | blank)
        side = policy._inputs(q, physics.angles(x), last)[:, 8:]
        predicted = q + forward(p, inputs(h, prev, older, side, q))
        previous = run.estimate(old, norm, h, prev, older, side)
        fill = jnp.where(mode == 1, previous, predicted)
        image = jnp.where((gate & (mode != 0))[:, None], fill, q)
        obs = jnp.concatenate([image, side], -1)
        u, new_h = policy._act(actor, obs, h)
        y, ticks = physics.step(x, last, u, s.disturbances[i])
        return (y, u, run.next_history(new_h, obs, prev, i)), (
            ticks,
            touch,
            blank,
            physics.angles(x)[:, 1],
        )

    state = (s.initial, jnp.broadcast_to(physics.NEUTRAL, (128, 4)), run.empty(actor, 128))
    _, (ticks, touch, blank, pitch) = jax.lax.scan(step, state, jnp.arange(task.N))
    assessment = task.assess(ticks, s)
    overlap, _ = task.geometry(ticks.reshape(-1, 128, 17), s.roll, s.half)
    # The previous command remains active for the first four of each six physics ticks.
    before = jnp.arange(task.N)[:, None] * 6 + 4 < overlap.argmax(0) + 1
    return dict(
        ok=assessment["success"],
        margin=assessment["margin"],
        valid=assessment["valid"],
        touch=(touch & before).sum(0),
        blank=(blank & before).sum(0),
        first=jnp.where((touch | blank).any(0), (touch | blank).argmax(0), -1),
        pitch=jnp.max(jnp.where(before, jnp.abs(pitch), 0.0), 0),
        roll=s.roll,
    )


def main() -> None:
    """Train or load each correction model and save paired outcomes by camera width."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[311])
    ap.add_argument("--modes", nargs="+", choices=LOSSES, default=["b", "v", "h", "vh"])
    ap.add_argument("--train-batches", type=int, default=32)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--map", type=int, default=441410)
    ap.add_argument("--probe", type=int, default=552538)
    ap.add_argument("--widths", nargs="+", type=int, default=[80, 48, 40, 32, 24])
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument(
        "--d455", action="store_true", help="Train on 87 by 58 degree field of view only"
    )
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    t = time.monotonic()
    actor = run.teacher()
    old, norm = run.load(HERE.parent / "native/weights/seed911-weight10.npz")
    probe = data(actor, args.probe, 8, d455=args.d455)
    fit = trainer(args.steps, args.batch)
    results = []
    episodes = {}
    for seed in args.seeds:
        if not args.models:
            train = data(
                actor,
                seed,
                args.train_batches,
                any(len(LOSSES[m]) > 3 for m in args.modes),
                args.d455,
            )
            init = initialize(seed, train[0].mean(0), jnp.maximum(0.02, train[0].std(0)))
            print(
                seed,
                "windows",
                len(train[0]),
                "probe",
                len(probe[0]),
                round(time.monotonic() - t, 1),
            )
        for name in args.modes:
            tag = f"seed{seed}-{name}"
            if args.models:
                p = {k: jnp.asarray(v) for k, v in np.load(args.models / (tag + ".npz")).items()}
                train_stats = None
            else:
                p, metrics = fit(
                    init,
                    actor,
                    train,
                    jax.random.key(seed + 9300),
                    jnp.array(
                        LOSSES[name] + (0.0,) * (int(len(train) > 4) + 3 - len(LOSSES[name]))
                    ),
                )
                train_stats = np.asarray(metrics).tolist()
                np.savez_compressed(args.out / (tag + ".npz"), **jax.device_get(p))
            stats = np.asarray(objective(p, actor, *probe)).tolist()
            print(tag, round(time.monotonic() - t, 1), "probe", stats)
            conditions = [(tag, 2)]
            if seed == args.seeds[0] and name == args.modes[0]:
                conditions = [("raw", 0), ("old", 1), *conditions]
            for label, which in conditions:
                for width in args.widths:
                    batches = [
                        fly(
                            actor,
                            old,
                            norm,
                            p,
                            jax.random.key(args.map + i),
                            jnp.int32(width),
                            jnp.int32(which),
                        )
                        for i in range(args.eval_batches)
                    ]
                    arr = jax.tree.map(lambda *parts: np.concatenate(parts), *batches)
                    assert arr["valid"].all()
                    prefix = f"w{width}-{label}"
                    for field, v in arr.items():
                        if field in ("ok", "margin") or which == 0:
                            episodes[prefix + "-" + field] = v
                    row = dict(
                        model=label,
                        width=width,
                        n=len(arr["ok"]),
                        success=int(arr["ok"].sum()),
                        touch=int((arr["touch"] > 0).sum()),
                        blank=int((arr["blank"] > 0).sum()),
                        median_mm=float(np.median(arr["margin"]) * 1000),
                    )
                    if which == 2:
                        row.update(train=train_stats, probe=stats)
                    results.append(row)
                    print(
                        prefix,
                        row["success"],
                        row["touch"],
                        row["blank"],
                        round(time.monotonic() - t, 1),
                    )
            (args.out / "results.json").write_text(
                json.dumps(results, indent=2, allow_nan=False) + "\n"
            )
            np.savez_compressed(args.out / "episodes.npz", **episodes)


if __name__ == "__main__":
    main()
