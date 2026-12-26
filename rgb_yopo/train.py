"""Progressive geometry distillation. Frozen trees never enter the optimizer."""

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import data, model, planner
from .tb import log_record


def partition(stage, params):
    keys = {
        "expert": ("depth", "plan"),
        "transfer": ("rgb", "auxiliary"),
        "adapt": ("plan",),
        "baseline": ("rgb", "plan"),
    }[stage]
    return ({k: params[k] for k in keys}, {k: p for k, p in params.items() if k not in keys})


def objective(stage, params, batch, depth_weight=0.5, single=False, progress=1.0):
    if stage == "expert":
        h = model.teacher(params["depth"], batch["depth"])
    else:
        images, pose = batch["images"], batch["pose"]
        if single or stage == "baseline":
            images = jnp.repeat(images[:, 1:], 2, axis=1)
            pose = jnp.zeros_like(pose).at[:, 3].set(1)
        h = model.student(params["rgb"], images, pose)
    if stage == "transfer":
        target = jax.lax.stop_gradient(model.teacher(params["depth"], batch["depth"]))
        return model.supervision(params["auxiliary"], h, target, batch["depth"], depth_weight)
    pred = model.predict(params["plan"], h, batch["obs"])
    return planner.objective(
        pred,
        batch["obs"],
        batch["boxes"],
        batch["pos"],
        batch["rot"],
        progress if stage == "adapt" else 1.0,
    )


def run_stage(args, params, stage, updates, offset):
    learn, frozen = partition(stage, params)
    warmup = min(updates // 10, 200)
    rate = args.lr if stage != "adapt" else args.lr * 0.4
    lr = (
        optax.warmup_cosine_decay_schedule(rate * 0.05, rate, warmup, updates, rate * 0.10)
        if warmup
        else rate
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr, weight_decay=1e-4))
    rng = jax.random.fold_in(
        jax.random.key(args.seed), ["expert", "transfer", "adapt", "baseline"].index(stage)
    )
    state = tx.init(learn)
    pairs = data.load_pairs(args.pairs) if args.pairs and stage == "transfer" else None

    def loss(p, frozen, batch):
        return objective(
            stage, {**p, **frozen}, batch, args.depth_weight, args.single, args.adapt_progress
        )

    @jax.jit
    def update(p, state, frozen, key, pairs):
        batch = data.sample(
            key, args.batch, stage != "expert", args.splats, args.robust, args.materials
        )
        if pairs is not None:
            batch = data.mix_pairs(batch, pairs, jax.random.fold_in(key, 37))
        (value, stats), grad = jax.value_and_grad(loss, has_aux=True)(p, frozen, batch)
        delta, state = tx.update(grad, state, p)
        return (
            optax.apply_updates(p, delta),
            state,
            dict(loss=value, grad=optax.global_norm(grad), **stats),
        )

    started = time.monotonic()
    print(stage, "trainable", sum(x.size for x in jax.tree.leaves(learn)), flush=True)
    history = []
    for i in range(1, updates + 1):
        learn, state, stats = update(learn, state, frozen, jax.random.fold_in(rng, i), pairs)
        history.append(stats)
        if i == 1 or i % args.interval == 0 or i == updates:
            values = {
                k: float(np.mean(v, dtype=np.float64))
                for k, v in zip(stats, zip(*(s.values() for s in jax.device_get(history))))
            }
            if not np.isfinite(list(values.values())).all():
                raise FloatingPointError(values)
            seconds = time.monotonic() - started
            print(stage, i, round(seconds, 1), {k: round(v, 4) for k, v in values.items()})
            with (args.out / "training.jsonl").open("a") as out:
                print(json.dumps(dict(stage=stage, step=i, seconds=seconds, **values)), file=out)
            log_record(args.out, i + offset, stage, seconds, values)
            history.clear()
        if i % args.save_every == 0 or i == updates:
            if stage in ("adapt", "baseline"):
                current = {**frozen, **learn}
                model.save(args.out / "policy.npz", {k: current[k] for k in ("rgb", "plan")})
            else:
                model.save(args.out / f"{stage}.npz", learn)
    return {**frozen, **learn}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--steps",
        nargs=3,
        type=int,
        default=(12000, 12000, 6000),
        metavar=("EXPERT", "TRANSFER", "ADAPT"),
    )
    p.add_argument("--batch", type=int, default=96)
    p.add_argument(
        "--splats",
        type=int,
        default=0,
        help="3DGS RGB pairs per batch (remaining pairs ray traced)",
    )
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--interval", type=int, default=200)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--expert", type=Path, help="Skip I using expert.npz")
    p.add_argument("--init-rgb", type=Path, help="Initialize II with a prior transfer.npz")
    p.add_argument("--pairs", type=Path, help="NPZ for half of each stage II batch")
    p.add_argument("--transfer", type=Path, help="Skip II using transfer.npz (also pass --expert)")
    p.add_argument("--depth-weight", type=float, default=0.5)
    p.add_argument(
        "--materials", action="store_true", help="Randomly fade textured surfaces to matte gray"
    )
    p.add_argument(
        "--adapt-progress",
        type=float,
        default=1.0,
        help="Stage III training multiplier for endpoint guidance",
    )
    p.add_argument(
        "--robust", action="store_true", help="Vary illumination, density and local goal bearing"
    )
    p.add_argument(
        "--single", action="store_true", help="Repeat current frame and remove relative motion"
    )
    p.add_argument(
        "--baseline",
        action="store_true",
        help="Single-image planning from scratch, first step budget",
    )
    args = p.parse_args()
    if (args.init_rgb or args.pairs) and (args.baseline or args.transfer):
        p.error("--init-rgb and --pairs require stage II")
    if args.pairs and (args.batch < 2 or args.splats > args.batch - args.batch // 2):
        p.error("--pairs requires batch >= 2 and room for external pairs after synthetic splats")
    if not 0 <= args.splats <= args.batch:
        p.error("splats must be within 0..batch")
    if (
        args.depth_weight < 0
        or min(
            *args.steps, args.batch, args.interval, args.save_every, args.lr, args.adapt_progress
        )
        <= 0
    ):
        p.error("training budgets, learning rate and intervals must be positive")
    if (args.transfer and not args.expert) or (args.baseline and (args.expert or args.transfer)):
        p.error("transfer requires expert, baseline requires random initialization")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(
        json.dumps(
            dict(**vars(args), jax=jax.__version__, device=str(jax.devices()[0])),
            default=str,
            indent=2,
        )
        + "\n"
    )
    params = jax.device_put(model.initialize(args.seed))
    if args.baseline:
        run_stage(args, params, "baseline", args.steps[0], 0)
    else:
        a, b, c = args.steps
        if args.expert:
            params.update(model.load(args.expert, ("depth", "plan")))
        else:
            params = run_stage(args, params, "expert", a, 0)
        if args.transfer:
            params.update(model.load(args.transfer, ("rgb", "auxiliary")))
        else:
            if args.init_rgb:
                params.update(model.load(args.init_rgb, ("rgb", "auxiliary")))
            else:
                params["rgb"]["cnn"] = model.transfer(params["depth"])
            params = run_stage(args, params, "transfer", b, a)
        model.save(args.out / "distilled.npz", {k: params[k] for k in ("rgb", "plan")})
        run_stage(args, params, "adapt", c, a + b)


if __name__ == "__main__":
    main()
