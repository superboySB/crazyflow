"""Single-GPU optimization of the RGB recurrent controller."""

import argparse
import hashlib
import json
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from crazyflow.paths import resource_path

from . import physics as ph
from . import policy as net
from . import task
from .passage import event_loss
from .rollout import Trace, rollout
from .tb import log_record

type _TrainingState = tuple[net.Params, optax.OptState, net.Params]
type _StepResult = tuple[_TrainingState, jax.Array]
type _Advance = Callable[[_TrainingState, task.Scene], _StepResult]
type _CostTerms = tuple[jax.Array, jax.Array, jax.Array]
type _CrossingTerms = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def optimizer(lr: float, steps: int) -> optax.GradientTransformation:
    """Clip the global gradient norm before Adam with a stagewise cosine schedule."""
    return optax.chain(
        optax.clip_by_global_norm(1.0), optax.adam(optax.cosine_decay_schedule(lr, steps, 0.08))
    )


def update(
    tx: optax.GradientTransformation, params: net.Params, state: optax.OptState, grad: net.Params
) -> tuple[net.Params, optax.OptState]:
    """Apply one gradient update and return the new policy and optimizer state."""
    delta, state = tx.update(grad, state, params)
    return optax.apply_updates(params, delta), state


VALID_SEED = 50291
FIELDS = (
    "success",
    "limit",
    "reference",
    "gust",
    "steep",
    "margin_mm",
    "tilt_deg",
    "cost",
    "collision",
    "reached",
)


def validation(
    params: net.Params, batch: int, max_roll: float = 30.0, min_roll: float = 0.0
) -> jax.Array:
    """Return metrics in FIELDS order, pairing the same initial flights across conditions."""

    def one(condition: jax.Array) -> jax.Array:
        h, d = condition
        s = task.sample(
            jax.random.key(VALID_SEED),
            batch,
            domain=d,
            height=h,
            min_roll=min_roll,
            max_roll=max_roll,
        )
        tr = rollout(params, s)
        info = task.assess(tr.ticks, s)
        steep = jnp.abs(s.roll) > jnp.pi / 9
        x = tr.ticks.reshape((-1, batch, 17))
        gate = x[jnp.argmin(jnp.abs(x[..., 0]), axis=0), jnp.arange(batch)]
        tilt = jnp.abs(ph.angles(gate)[:, 0] - s.roll)
        return jnp.array(
            [
                info["success"].mean(),
                (steep & info["success"]).sum() / jnp.maximum(steep.sum(), 1),
                jnp.where(jnp.isfinite(info["margin"]), info["margin"], -0.2).mean() * 1000,
                jnp.rad2deg(tilt.mean()),
                tr.cost.mean(),
                info["collision"].mean(),
                info["passed"].mean(),
            ]
        )

    scores = jax.lax.map(
        one,
        jnp.array([[task.HEIGHT, 1.0], [0.05, 1.0], [0.22 * 0.04 / 0.13, 1.0], [task.HEIGHT, 1.5]]),
    )
    return jnp.concatenate([scores[:, 0], scores[0, 1:]])


def costs(tr: Trace, s: task.Scene, alignment: float) -> _CostTerms:
    """Penalize worst clearance at 150 Hz and misalignment near the aperture."""
    x = tr.ticks.reshape((-1, tr.ticks.shape[2], 17))
    overlap, margin = task.geometry(x, s.roll, s.half)
    basis = task.frame(s.roll)
    local = (basis @ x[..., :3, None])[..., 0]
    mismatch = (basis @ ph.rotation(x))[..., 2, :2]
    near = jax.lax.stop_gradient(jax.nn.softmax(-0.5 * (x[..., 0] / 0.055) ** 2, axis=0))
    error = 1100 * local[..., 2] ** 2 + 12 * local[..., 1] ** 2 + 3 * jnp.sum(mismatch**2, -1)
    if alignment:
        # Short-axis velocity and projected box tilt must remain small at both edges.
        speed = (basis @ x[..., 7:10, None])[..., 2, 0]
        error += alignment * (
            2.5 * speed**2 + 15 * jnp.sum(mismatch**2, -1) + 0.004 * jnp.sum(x[..., 10:12] ** 2, -1)
        )
    center = (near * error).sum(0)
    deficit = jnp.where(overlap, 0.002 - margin, -1.0)
    w = jax.lax.stop_gradient(jax.nn.softmax(deficit / 0.0009, axis=0))
    loss = (w * (0.001 * jax.nn.softplus(deficit / 0.001) / 0.010) ** 2).sum(0)
    return tr.cost.mean(0), center, loss


def crossing_loss(
    tr: Trace,
    scene: task.Scene,
    a: argparse.Namespace,
    *,
    geometry: Callable[
        [jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]
    ] = task.geometry,
) -> tuple[jax.Array, _CrossingTerms]:
    """Penalize tilt and clearance throughout the crossing with a robust loss.

    Return the batch loss and the mean tracking cost, alignment cost, clearance
    penalty and forward speed near the opening.
    """
    detach = jax.lax.stop_gradient
    x = tr.ticks.reshape((-1, a.batch, 17))
    overlapping, margin = geometry(x, scene.roll, scene.half)
    basis = task.frame(scene.roll)
    yz = (basis @ x[..., :3, None])[..., 1:, 0]
    vel = (basis @ x[..., 7:10, None])[..., 2, 0]
    dtheta = (basis @ ph.rotation(x))[..., 2, :2]
    angular = x[..., 10:12]
    near = detach(jax.nn.softmax(-0.5 * (x[..., 0] / 0.050) ** 2, axis=0))
    # For training only, all 150 Hz states of the pass are supervised.
    goal = a.vpen * (x[..., 7] - a.vx) ** 2 + a.rates * jnp.sum(angular**2, -1)
    cent = a.center * (yz[..., 1] ** 2) + a.lat * (yz[..., 0] ** 2)
    align = a.angle * jnp.sum(dtheta**2, -1) + a.speed * vel**2
    terms = (near * (goal + cent + align)).sum(0)
    if a.heading_penalty:
        # Keep the optical axis close to the gate normal on approach. Heading
        # is only used in the loss, never as feedback to the RGB actor.
        approach = detach(jax.nn.softmax(-0.5 * ((x[..., 0] + 0.60) / 0.32) ** 2, axis=0))
        side = ph.rotation(x)[..., 1, 0]
        terms += a.heading_penalty * (approach * side**2).sum(0)
    frac = jnp.where(overlapping, (a.reserve - margin) / 0.005, -200.0)
    tail = detach(jax.nn.softmax(frac / a.temp, axis=0))
    excess = (a.temp * jax.nn.softplus(frac / a.temp)) ** 2
    impact = a.clearance * (tail * excess).sum(0)
    tracker = a.tracking * tr.cost.mean(0)
    obj = terms + impact + tracker
    # Use Cauchy-robust loss against large misses caused by motor saturation.
    robust = a.delta * jnp.log1p(obj / a.delta)
    if a.edge:
        robust *= 1 + a.edge * ((scene.roll * 6 / jnp.pi) ** 2 - 1 / 3)
    if a.recovery:
        floor = jax.nn.relu(-1.22 - x[..., 2]).max(0)
        missed = jax.nn.relu(0.40 - x[-1, :, 0])
        robust += a.recovery * (jnp.log1p(floor**2) + jnp.log1p(missed**2))
    return robust.mean(), (
        tracker.mean(),
        terms.mean(),
        impact.mean(),
        (near * x[..., 7]).sum(0).mean(),
    )


def make_step(
    args: argparse.Namespace, params: net.Params
) -> tuple[_TrainingState, _Advance, list[str]]:
    """Build a stage's initial state, differentiable update and metric names.

    The state contains the training weights, Adam state and validation weights.
    The last entry follows the moving average when the stage enables it.
    """
    tx = optimizer(args.lr, args.steps)

    def advance(carry: _TrainingState, scene: task.Scene) -> _StepResult:
        p, state, average = carry

        def loss(actor: net.Params) -> tuple[jax.Array, _CostTerms | _CrossingTerms]:
            tr = rollout(actor, scene, augment=args.augment, stable_grad=True, remat=args.remat)
            if args.vx:
                if args.passage:
                    return event_loss(tr, scene, args)
                return crossing_loss(tr, scene, args)
            tracking, center, violation = costs(tr, scene, args.alignment)
            objective = args.tracking * tracking + center + args.clearance * violation
            robust = 0.4 * (jnp.sqrt(1 + objective / 0.2) - 1.0)
            return robust.mean(), (tracking.mean(), center.mean(), violation.mean())

        (value, parts), g = jax.value_and_grad(loss, has_aux=True)(p)
        new, state = update(tx, p, state, g)
        if args.wide != 1:
            # Use a separate rate for the image embedding and recurrent layers.
            new = {
                key: (
                    v
                    if key.startswith(("out", "rate", "wide", "acro", "fuse", "hidden"))
                    else p[key] + args.wide * (v - p[key])
                )
                for key, v in new.items()
            }
        if args.ema:
            average = jax.tree.map(lambda x, y: x + (y - x) * (1 - args.ema), average, new)
        else:
            average = new
        return (new, state, average), jnp.array([value, optax.global_norm(g), *parts])

    return (
        (params, tx.init(params), params),
        advance,
        ["objective", "gradient_norm", "tracking", "center", "violation"]
        + (["vx"] if args.vx else []),
    )


def train(args: argparse.Namespace) -> None:
    """Train one stage and save its validation winner, final weights and learning curves."""
    actor = (
        net.init_rate(jax.random.key(args.seed))
        if args.init == "random-rate"
        else net.load_policy(args.init)
    )
    if net.control_name(actor).endswith("-multi"):
        raise ValueError("Train each image-selected policy separately before bundling")
    if args.wide_attitude:
        actor = net.widen_attitude(actor)
    if args.attitude_80:
        actor = net.widen_attitude(actor, 80)
    if args.rate_10:
        actor = net.widen_rate(actor)
    carry, advance, names = make_step(args, actor)

    def step(carry: _TrainingState, key: jax.Array) -> _StepResult:
        # Preserve the random streams of the initial and high-speed curricula.
        if args.vx:
            k, d, h = jax.random.split(key, 3)
        else:
            k, h, d, _ = jax.random.split(key, 4)
        height = jax.random.uniform(h, (args.batch,), minval=args.height_min, maxval=args.height)
        domain = jax.random.uniform(d, (args.batch, 1), minval=args.domain_min, maxval=args.domain)
        scene = task.sample(
            k,
            args.batch,
            height=height,
            domain=domain,
            heading_jitter=np.deg2rad(args.heading_jitter),
            min_roll=args.min_roll,
            max_roll=args.max_roll,
        )
        return advance(carry, scene)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "device": jax.devices()[0].device_kind,
        "obs": "rgb",
        "control": net.control_name(actor),
        "init_hash": None
        if args.init == "random-rate"
        else hashlib.sha256(Path(args.init).read_bytes()).hexdigest(),
        "validation_seed": VALID_SEED,
        "jax": jax.__version__,
        "update_names": names,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(config))
    validate = jax.jit(lambda p: validation(p, args.val_batch, args.max_roll, args.min_roll))
    key = jax.random.key(args.seed)
    start = time.monotonic()
    best = -np.inf
    values = None

    @jax.jit
    def chunk(carry: _TrainingState, indices: jax.Array) -> _StepResult:
        return jax.lax.scan(lambda c, i: step(c, jax.random.fold_in(key, i)), carry, indices)

    score_weights = np.array([0.80, 0.13, 0.02, 0.05] if args.vx else [0.55, 0.2, 0.1, 0.15])
    previous = 0
    elapsed = compilation = 0.0
    for i in [0, *range(args.interval, args.steps, args.interval), args.steps]:
        if i:
            indices = jnp.arange(previous + 1, i + 1, dtype=jnp.int32)
            t = time.monotonic()
            compiled = chunk.lower(carry, indices).compile()
            compilation += time.monotonic() - t
            t = time.monotonic()
            carry, updates = jax.block_until_ready(compiled(carry, indices))
            elapsed += time.monotonic() - t
            values = np.asarray(updates).mean(0) if args.vx else np.asarray(updates)[-1]
            previous = i
        stats = np.asarray(validate(carry[2]))
        score = float(stats[:4] @ score_weights)
        if net.is_rate(actor):
            score -= 1e-5 * float(stats[7])
        row = dict(zip(FIELDS, map(float, stats), strict=True))
        row.update(
            score=score,
            step=i,
            seconds=round(time.monotonic() - start, 3),
            train_seconds=elapsed,
            compile_seconds=compilation,
            decisions_per_second=i * args.batch * task.N / max(1.0e-9, elapsed),
            peak_mib=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**20,
            samples=i * args.batch * task.N,
            update=np.asarray(values).tolist() if i else [],
        )
        if not np.isfinite(stats).all() or not np.isfinite(row["update"]).all():
            raise ArithmeticError("nonfinite weights or metrics")
        with (out / "curve.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        log_record(out, row, config)
        print(json.dumps(row))
        if score > best:
            best = score
            (out / "best.json").write_text(json.dumps(row, indent=2) + "\n")
            net.save(out / "best.npz", carry[2])
        net.save(out / "last.npz", carry[2])


def main() -> None:
    """Run a selected stage or initialize each successive stage from its predecessor's winner."""
    with resource_path("config/training.toml").open("rb") as f:
        stages = tomllib.load(f)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", default="outputs/initial.npz")
    p.add_argument("--output", required=True, help="New run directory under outputs/")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--stage", choices=list(stages), help="One stage, initialized from --init")
    group.add_argument("--recipe", action="store_true", help="Train all stages in order")
    p.add_argument(
        "--remat",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Recompute RGB activations to save device memory",
    )
    for key in ("batch", "steps", "interval", "val_batch", "seed"):
        p.add_argument("--" + key.replace("_", "-"), type=int)
    for key in ("lr", "height", "domain", "tracking", "clearance", "alignment"):
        p.add_argument("--" + key, type=float)
    p.add_argument(
        "--heading-jitter",
        type=float,
        help="Train with a uniform initial heading error in ±degrees. Validation stays fixed.",
    )
    p.add_argument("--max-roll", type=float, help="Absolute gate roll limit in degrees")
    p.add_argument("--heading-penalty", type=float, default=0.0)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--min-roll", type=float, default=0.0, help="Lower absolute gate roll in degrees"
    )
    p.add_argument(
        "--passage",
        action="store_true",
        help="Differentiate through the interpolated crossing time",
    )
    p.add_argument(
        "--recovery", type=float, default=0.0, help="Penalty for low altitude or incomplete passage"
    )
    p.add_argument("--edge", type=float, help="Weight large rolls more in speed stages [0, 3]")
    p.add_argument("--vx", type=float, help="Target forward speed (m/s) in speed stages")
    p.add_argument("--lat", type=float, help="Long-axis centering weight in speed stages")
    for key in ("angle", "speed", "rates", "delta", "vpen", "center", "reserve"):
        p.add_argument("--" + key, type=float)
    p.add_argument(
        "--wide-attitude",
        action="store_true",
        help="Compare 50-degree attitude limits using a 30-degree attitude checkpoint",
    )
    p.add_argument(
        "--attitude-80", action="store_true", help="Raise attitude command limit to 80 degrees"
    )
    p.add_argument(
        "--rate-10",
        action="store_true",
        help="Increase the roll and pitch rate command range to 10 rad/s",
    )
    args = p.parse_args()
    if sum([args.wide_attitude, args.attitude_80, args.rate_10]) > 1:
        p.error("choose one action range")
    if min(args.heading_penalty, args.recovery) < 0:
        p.error("loss weights must be nonnegative")
    if args.passage and (args.recovery or args.heading_penalty):
        p.error("passage has its own recovery penalty and no heading term")
    defaults = dict(
        interval=100,
        ema=0.0,
        edge=0.0,
        wide=1.0,
        vx=0.0,
        height_min=0.05,
        domain_min=0.85,
        alignment=0.0,
        heading_jitter=0.0,
        max_roll=30.0,
    )
    initial = args.init
    for name in stages if args.recipe else [args.stage or "adapt"]:
        cfg = stages[name]
        speed_keys = (
            "edge",
            "vx",
            "lat",
            "angle",
            "speed",
            "rates",
            "delta",
            "vpen",
            "center",
            "reserve",
        )
        if "vx" not in cfg and (
            any(getattr(args, k) is not None for k in speed_keys)
            or args.passage
            or args.recovery
            or args.heading_penalty
        ):
            p.error("speed objective weights require a speed stage")
        options = {**defaults, "val_batch": 1024 if "vx" in cfg else 512, **cfg}
        options.update({k: v for k, v in vars(args).items() if v is not None})
        options.update(stage=name, init=initial)
        if args.recipe:
            options["output"] = str(Path(args.output) / name)
        a = argparse.Namespace(**options)
        if min(a.steps, a.interval, a.batch, a.val_batch, a.lr) <= 0:
            p.error("steps, interval, batch sizes and learning rate must be positive")
        if not 0 <= a.min_roll <= a.max_roll <= 90:
            p.error("require 0 <= min-roll <= max-roll <= 90 degrees")
        if "vx" in cfg and (
            a.edge > 3 or min(a.vx, a.delta) <= 0 or min(getattr(a, k) for k in speed_keys) < 0
        ):
            p.error("require nonnegative weights, edge <= 3, vx > 0, delta > 0")
        if not 0 <= a.heading_jitter <= 180:
            p.error("--heading-jitter must lie in [0, 180] degrees")
        if (
            a.height < a.height_min
            or a.domain < a.domain_min
            or min(a.alignment, a.tracking, a.clearance) < 0
        ):
            p.error("invalid height/domain range or negative loss weight")
        train(a)
        initial = str(Path(a.output) / "best.npz")
        # Subsequent recipe stages inherit the expanded output layer.
        args.wide_attitude = args.attitude_80 = args.rate_10 = False


if __name__ == "__main__":
    main()
