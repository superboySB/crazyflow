"""Continue the published third-index expert with narrow-field BPTT and wide-view targets."""

import argparse
import hashlib
import json
import math
import time
import tomllib
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.gap.run import SOURCE, STOP, encode, predict, scene
from zuanfeng import bundle, physics, policy, task, train, vision
from zuanfeng.rollout import Trace

ARMS = {
    "bptt": (0.0, 0.0),
    "h10": (10.0, 0.0),
    "f10": (0.0, 10.0),
    "hf10": (10.0, 10.0),
    "h1": (1.0, 0.0),
    "f1": (0.0, 1.0),
}
F = 40 / math.tan(math.radians(60))
ROI = (np.abs(np.arange(80) - 39.5) / F <= math.tan(math.radians(43.5)))[None, :] & (
    np.abs(np.arange(60) - 29.5) / F <= math.tan(math.radians(29))
)[:, None]
assert ROI.sum() == 44 * 26


def observe(rgb: jax.Array) -> tuple:
    """Hold focal length and the original pixel coordinates, mask all other pixels to black."""
    region = jnp.asarray(ROI)[None]
    roi = vision.features(jnp.where(region[..., None], rgb, 0.0))
    wide = vision.features(rgb)
    active = 0.45 * rgb[..., 1] + 0.55 * rgb[..., 2] - 0.5 * rgb[..., 0] > 0.015
    lost = (~region & active).any((1, 2))
    return roi, wide, lost


def record(actor: dict, s: task.Scene, wide_control: jax.Array) -> tuple:
    """The actor controls its own flights. Wide measurements are detached teacher labels."""
    n = len(s.initial)

    def sense(x: jax.Array, u: jax.Array, h: jax.Array, i: jax.Array) -> tuple:
        camera = jnp.where(x[:, 0:1] < -0.27, x, STOP(x))
        rgb = vision.render(
            camera[:, :3], physics.rotation(camera), s.roll, s.half, s.sensor_keys[i]
        )
        q, w, mask = observe(rgb)
        rp = physics.angles(x)
        obs = policy._inputs(jnp.where(wide_control, w, q), rp, u)
        command, memory = policy._act(actor, obs, h)
        return command, memory, STOP(obs), STOP(policy._inputs(w, rp, u)), STOP(mask)

    act = jax.checkpoint(sense, prevent_cse=False)

    def step(carry: tuple, i: jax.Array) -> tuple:
        x, u, h = carry
        cmd, h, obs, wide, mask = act(x, u, h, i)
        y, ticks = physics.step(x, u, cmd, s.disturbances[i])
        cost = task.cost(y, s.ref[i + 1], s.roll, cmd, u, i)
        return (y, cmd, h), (Trace(cost, ticks), obs, wide, mask, STOP(cmd))

    init = s.initial, jnp.broadcast_to(physics.NEUTRAL, (n, 4)), policy.empty_history(actor, n)
    return jax.lax.scan(step, init, jnp.arange(task.N))[1]


def weights(mask: jax.Array) -> jax.Array:
    """Restrict supervision to genuinely cropped, noninitial decisions through frame 16."""
    keep = mask[1:17].astype(jnp.float32)
    return keep / jnp.maximum(1.0, keep.sum())


def auxiliary(
    actor: dict,
    head: tuple,
    teacher: dict,
    obs: jax.Array,
    wide: jax.Array,
    mask: jax.Array,
    u: jax.Array,
    coeff: jax.Array,
) -> tuple:
    """Distill current or predict next wide-view teacher memory from detached rollout data."""
    h = encode(actor, STOP(obs[:17]))[1:17]
    target = STOP(encode(teacher, STOP(wide[:18])))
    w = weights(mask)

    def avg(delta: jax.Array) -> jax.Array:
        return jnp.sum(w * jnp.mean(delta**2, -1))

    now = avg(h - target[1:17])
    source = STOP(h) + coeff[1] * (h - STOP(h))
    later = avg(predict(head, source, STOP(u[1:17])) - target[2:18])
    return coeff[0] * now + later, jnp.stack([now, later, avg(h - target[2:18]), mask[1:17].mean()])


def config(args: argparse.Namespace) -> argparse.Namespace:
    """Keep the original large-angle stage coefficients across arms."""
    cfg = tomllib.loads(Path("config/training.toml").read_text())["speed4"]
    cfg.update(
        batch=args.batch,
        steps=args.steps,
        lr=args.lr,
        tracking=0.000095,
        edge=0.0,
        lat=26.0,
        vx=2.87,
        vpen=0.077,
        angle=12.0,
        rates=0.005,
        speed=2.3,
        center=1900.0,
        delta=0.069,
        clearance=0.23,
        reserve=0.0015,
        heading_penalty=1.75,
        recovery=0.3,
    )
    return argparse.Namespace(**cfg)


def trainer(args: argparse.Namespace) -> tuple:
    """Train all actors identically apart from the two optional encoder gradients."""
    cfg = config(args)
    tx = train.optimizer(cfg.lr, cfg.steps)
    htx = optax.adam(0.002)

    def init(actor: dict, seed: int) -> tuple:
        k1, k2 = jax.random.split(jax.random.key(seed + 10000))
        head = (
            jax.random.normal(k1, (100, 96)) * 0.1,
            jnp.zeros(96),
            0.01 * jax.random.normal(k2, (96, 96)) / math.sqrt(96),
            jnp.zeros(96),
        )
        return actor, tx.init(actor), actor, head, htx.init(head)

    def objective(
        actor: dict, head: tuple, teacher: dict, s: task.Scene, coeff: jax.Array
    ) -> tuple:
        tr, obs, wide, mask, u = record(actor, s, jnp.bool_(False))
        control, _ = train.crossing_loss(tr, s, cfg)
        extra, metrics = auxiliary(actor, head, teacher, obs, wide, mask, u, coeff)
        return control + extra, (control, metrics)

    grad = jax.value_and_grad(objective, (0, 1), has_aux=True)

    @jax.jit
    def chunk(
        state: tuple, teacher: dict, key: jax.Array, coeff: jax.Array, start: jax.Array
    ) -> tuple:
        def step(carry: tuple, i: jax.Array) -> tuple:
            actor, opt, avg, head, hopt = carry
            world = scene(jax.random.fold_in(key, i), cfg.batch, True)
            (_, (control, metrics)), (g, hg) = grad(actor, head, teacher, world, coeff)
            update, opt = train.update(tx, actor, opt, g)
            new = {
                k: (
                    v
                    if k.startswith(("acro", "fuse", "hidden"))
                    else actor[k] + cfg.wide * (v - actor[k])
                )
                for k, v in update.items()
            }
            avg = jax.tree.map(lambda x, y: x + (y - x) * (1 - cfg.ema), avg, new)
            head, hopt = train.update(htx, head, hopt, hg)
            return (new, opt, avg, head, hopt), jnp.array([control, *metrics, optax.global_norm(g)])

        return jax.lax.scan(step, state, start + 1 + jnp.arange(args.chunk))

    return init, chunk


@jax.jit
def evaluate(actor: dict, key: jax.Array, wide: jax.Array) -> tuple:
    """Original closed-loop scoring, independent of teacher memory or a predictor."""
    s = scene(key, 128, False)
    tr, _, _, mask, _ = record(actor, s, wide)
    score = task.assess(tr.ticks, s)
    return score["success"], score["margin"], score["valid"], mask[1:17].any(0)


def score(actor: dict, seed: int, batches: int, wide: bool = False) -> dict:
    """Preserve every episode including failed flights."""
    rows = [
        jax.device_get(evaluate(actor, jax.random.key(i), jnp.bool_(wide)))
        for i in range(seed, seed + batches)
    ]
    passed, margin, valid, lost = [np.concatenate(c) for c in zip(*rows, strict=True)]
    assert valid.all()
    return dict(success=passed, margin_mm=1000 * margin, clipped=lost)


def main() -> None:
    """Run matched trials, with the final EMA used for the primary comparison."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--lr", type=float, default=2.7e-5)
    p.add_argument("--seeds", nargs="+", type=int, default=[1801])
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["bptt", "h10", "f10"])
    p.add_argument("--eval-seed", type=int, default=1818000)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--parallel", action="store_true")
    p.add_argument("--checkpoints", nargs="+", type=Path)
    args = p.parse_args()
    assert args.steps % args.chunk == 0
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    setup = {
        **vars(args),
        "jax": jax.__version__,
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "device": jax.devices()[0].device_kind,
        "config": vars(config(args)),
    }
    (root / "settings.json").write_text(json.dumps(setup, indent=2, default=str) + "\n")
    teacher = jax.tree.map(jnp.asarray, bundle.extract(SOURCE, 3))

    def save_scores(tag: str, actor: dict) -> None:
        for wide in [False, True]:
            rows = score(actor, args.eval_seed, args.eval_batches, wide)
            flag = "wide" if wide else "roi"
            print(
                tag,
                flag,
                int(rows["success"].sum()),
                len(rows["success"]),
                round(float(np.median(rows["margin_mm"])), 4),
                flush=True,
            )
            np.savez_compressed(root / f"{tag}-{flag}.npz", **rows)

    save_scores("initial", teacher)
    if args.checkpoints:
        for file in args.checkpoints:
            save_scores(file.stem, policy.load_policy(file))
        return
    init, chunk = trainer(args)
    start = time.monotonic()
    if args.parallel:
        paired(args, teacher, init, chunk, save_scores)
        return
    for seed in args.seeds:
        first = None
        for arm in args.arms:
            carry = init(teacher, seed)
            tag = f"{seed}-{arm}"
            with (root / f"{tag}.jsonl").open("x") as f:
                for i in range(0, args.steps, args.chunk):
                    carry, metrics = chunk(
                        carry, teacher, jax.random.key(seed), jnp.array(ARMS[arm]), jnp.int32(i)
                    )
                    values = np.asarray(metrics)
                    assert np.isfinite(values).all()
                    if i == 0:
                        if first is None:
                            first = values[0, :5]
                        np.testing.assert_allclose(values[0, :5], first, atol=2e-6)
                    step = i + args.chunk
                    peak = (jax.devices()[0].memory_stats() or {}).get(
                        "peak_bytes_in_use", 0
                    ) / 2**20
                    row = dict(
                        step=step,
                        seconds=round(time.monotonic() - start, 2),
                        mean=values.mean(0).tolist(),
                        first=values[0].tolist(),
                        peak_mib=round(peak, 2),
                    )
                    if step in (100, 400, 800, 1600, 3200) or step == args.steps:
                        curve = score(carry[2], args.eval_seed + 1000, 4)
                        row["development"] = int(curve["success"].sum())
                    print(json.dumps(row), file=f, flush=True)
                    print(
                        tag,
                        step,
                        row["seconds"],
                        "cost/h/f",
                        values.mean(0)[:3],
                        "grad",
                        values[:, 5].mean(),
                        row.get("development"),
                        row["peak_mib"],
                        flush=True,
                    )
            _, _, avg, head, _ = carry
            policy.save(root / f"{tag}.npz", avg)
            np.savez_compressed(
                root / f"{tag}-head.npz", **{f"w{i}": np.asarray(x) for i, x in enumerate(head)}
            )
            save_scores(tag, policy.load_policy(root / f"{tag}.npz"))


def paired(
    args: argparse.Namespace, teacher: dict, init: Callable, chunk: Callable, save_scores: Callable
) -> None:
    """Vectorize complete and independent optimizer states, with paired seeds and scenes."""
    trials = [(seed, arm) for seed in args.seeds for arm in args.arms]
    tags = [f"{seed}-{arm}" for seed, arm in trials]
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *[init(teacher, seed) for seed, _ in trials])
    coeff = jnp.array([ARMS[arm] for _, arm in trials])
    keys = jnp.stack([jax.random.key(seed) for seed, _ in trials])
    update = jax.jit(jax.vmap(chunk, in_axes=(0, None, 0, 0, None)))
    start = time.monotonic()
    root = args.output
    for i in range(0, args.steps, args.chunk):
        states, terms = update(states, teacher, keys, coeff, jnp.int32(i))
        values = np.asarray(terms)
        assert np.isfinite(values).all()
        if i == 0:
            for seed in args.seeds:
                rows = values[[j for j, (a, _) in enumerate(trials) if a == seed], 0, :5]
                np.testing.assert_allclose(rows, np.broadcast_to(rows[0], rows.shape), atol=2e-6)
        elapsed = round(time.monotonic() - start, 2)
        peak = round((jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**20, 2)
        step = i + args.chunk
        print(step, elapsed, "peak MiB", peak, "cost", values[:, :, 0].mean(1), flush=True)
        for j, tag in enumerate(tags):
            row = dict(
                step=step,
                seconds=elapsed,
                mean=values[j].mean(0).tolist(),
                first=values[j, 0].tolist(),
                peak_mib=peak,
            )
            if step in (100, 400, 800, 1600, 3200) or step == args.steps:
                actor = jax.tree.map(lambda x: x[j], states[2])
                curve = score(actor, args.eval_seed + 1000, 4)
                row["development"] = int(curve["success"].sum())
                print(tag, step, "development", row["development"], flush=True)
            with (root / f"{tag}.jsonl").open("a") as f:
                print(json.dumps(row), file=f)
    for j, tag in enumerate(tags):
        avg = jax.tree.map(lambda x: x[j], states[2])
        head = jax.tree.map(lambda x: x[j], states[3])
        policy.save(root / f"{tag}.npz", avg)
        np.savez_compressed(
            root / f"{tag}-head.npz", **{f"w{i}": np.asarray(x) for i, x in enumerate(head)}
        )
    for tag in tags:
        save_scores(tag, policy.load_policy(root / f"{tag}.npz"))


if __name__ == "__main__":
    main()
