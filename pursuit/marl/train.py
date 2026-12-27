"""Matched decision budgets, independent validation and recorded wall-clock costs."""

import csv
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from pursuit import flight, learning

from . import common as c
from . import real, world


def validator(cfg, low, tables):
    n = cfg["validation"]
    scene = c.train_scene(jax.random.key(603907), n)
    noise = jnp.zeros((c.H, n, 3, 3))

    @jax.jit
    def validate(net):
        reward, scores = real.episode(low, tables, net, scene, noise, "test")
        s = flight.summary(scores)
        return {
            "val/score": learning.validation_score(s).mean(),
            "val/success": s["success"].mean(),
            "val/safe": s["safe"].mean(),
            "val/first_s": 0.01 * s["first"].mean(),
            "val/hard_reward": s["reward"].mean(),
            "val/reward": reward.mean(),
        }

    return validate


def train(args, cfg):
    low, meta = learning.read(world.LOW)
    tables = meta["tables"]
    model_s = 0.0
    model = None
    online = args.stage in ("supermimic", "direct")
    if args.stage != "mappo" and not online:
        model = c.read(args.world / "best.npz")
        model_s = json.loads((args.world / "timing.json").read_text())["total_s"]
    if online:
        from .online import build

        init, update = build(cfg, low, tables, physical=args.stage == "direct")
    elif args.stage == "mabptt-value":
        from .bootstrap import build

        init, update = build(cfg, model, tables)
    elif args.stage in ("mabptt", "mabptt-full"):
        from .imagine import build

        init, update = build(cfg, model, tables)
    else:
        from .ppo import build

        init, update = build(cfg, low, tables, model)
    validate = validator(cfg, low, tables)
    n = cfg["batch"]
    for seed in args.seeds or cfg["seeds"]:
        directory = args.root / args.stage / str(seed)
        log = learning.Log(
            directory, dict(**cfg, seed=seed, algorithm=args.stage, device=str(jax.devices()[0]))
        )
        actor = c.actor_init(seed)
        params = init(seed, actor)
        key = jax.random.key(seed + 1000)
        t0 = time.monotonic()
        update.lower(params, key).compile()
        validate.lower(actor).compile()
        compile_s = time.monotonic() - t0
        training = validation = 0.0
        best = float("-inf")
        history = []
        print(args.stage, seed, "compile", round(compile_s, 3), flush=True)
        for step in range(cfg["updates"] + 1):
            metrics = {}
            if step:
                t0 = time.monotonic()
                params, stats = update(params, jax.random.fold_in(key, step))
                jax.block_until_ready(stats)
                training += time.monotonic() - t0
                if step == 1 or step % 4 == 0:
                    metrics.update(jax.device_get(stats))
            if step % cfg["validate_every"] == 0 or step in (cfg["updates"] - 4, cfg["updates"]):
                t0 = time.monotonic()
                vals = jax.device_get(validate(params[0]))
                validation += time.monotonic() - t0
                score = float(vals["val/score"])
                if score > best:
                    best = score
                    c.save(directory / "best.npz", params[0], result=best, step=step, seed=seed)
                    if "online" in cfg:
                        # Only improvements can be selected under a shorter resource budget.
                        snapshots = directory / "snapshots"
                        snapshots.mkdir(exist_ok=True)
                        c.save(
                            snapshots / f"{step}.npz", params[0], result=best, step=step, seed=seed
                        )
                    if online or args.stage == "mabptt-value":
                        c.save(directory / "critic.npz", params[2], step=step)
                        if online and params[4] is not None:
                            c.save(directory / "online.npz", params[4], step=step)
                metrics.update(vals)
                history.append(
                    dict(
                        step=step,
                        team_steps=step * n * c.H,
                        train_s=training,
                        validate_s=validation,
                        total_s=training + validation + model_s,
                        **{k: float(v) for k, v in vals.items()},
                    )
                )
            if metrics:
                if not all(np.isfinite(float(v)) for v in metrics.values()):
                    raise FloatingPointError(f"{seed=} {step=} {metrics}")
                log.write(
                    step,
                    dict(
                        **metrics,
                        train_s=training,
                        validate_s=validation,
                        team_steps=step * n * c.H,
                    ),
                )
        with (directory / "validation.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=history[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)
        log.writer.close()
        (directory / "timing.json").write_text(
            json.dumps(
                dict(
                    compile_s=compile_s,
                    train_s=training,
                    validate_s=validation,
                    world_s=model_s,
                    total_s=training + validation + model_s,
                ),
                indent=2,
            )
            + "\n"
        )
