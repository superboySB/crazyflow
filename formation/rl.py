"""On-policy shared actor and centralized team-aware critic in Crazyflow."""

import csv
import json
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import episode, policy, task
from .log import Log


def advantages(reward, value, done, gamma, lam):
    """Use one bootstrap mask across team members. No rewards cross the first contact."""
    keep = 1.0 - done[..., None].astype(value.dtype)
    delta = reward + gamma * keep * jnp.concatenate([value[1:], jnp.zeros_like(value[:1])]) - value

    def step(tail, item):
        x, cont = item
        a = x + gamma * lam * cont * tail
        return a, a

    return jax.lax.scan(step, jnp.zeros_like(value[0]), (delta, keep), reverse=True)[1]


def flatten(x):
    """Collapse decision time, world and vehicle axes into one sample axis."""
    return x.reshape(-1, *x.shape[3:])


def policy_loss(actor, obs, u, logp, adv, weight, clip, entropy):
    """Compute the weighted clipped PPO loss, entropy and update diagnostics."""
    logits = policy.logits(actor, obs)
    lp = jax.nn.log_softmax(logits)
    new = jnp.take_along_axis(lp, u[:, None], -1)[:, 0]
    log_r = new - logp
    ratio = jnp.exp(jnp.clip(log_r, -15.0, 15.0))
    surrogate = jnp.minimum(adv * ratio, adv * jnp.clip(ratio, 1.0 - clip, 1.0 + clip))
    ent = -jnp.sum(lp * jax.nn.softmax(logits), -1)
    objective = -jnp.sum(weight * (surrogate + entropy * ent))
    return objective, dict(
        entropy=jnp.sum(weight * ent),
        kl=jnp.sum(weight * (ratio - 1.0 - log_r)),
        clipfrac=jnp.sum(weight * (jnp.abs(ratio - 1.0) > clip)),
    )


def create(cfg, tables):
    """Build seeded optimizers, an on-policy update and physical validation."""
    b = cfg["batch"]
    shape = cfg["shape"]
    count = b * task.H * len(task.SHAPES[shape])
    mini = cfg["minibatches"]
    if count % mini:
        raise ValueError("Total agent decisions must be divisible by minibatches")
    epochs = cfg["epochs"]

    def optimizer(lr):
        schedule = optax.cosine_decay_schedule(lr, cfg["updates"] * mini * epochs, alpha=0.15)
        return optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule, eps=1e-5))

    actor_opt, value_opt = optimizer(cfg["actor_lr"]), optimizer(cfg["critic_lr"])

    def init(seed):
        a, v = policy.networks(seed)
        return a, v, actor_opt.init(a), value_opt.init(v)

    @jax.jit
    def update(params, key, columns, balls, strength, weights=None):
        a, x, k = jax.random.split(key, 3)
        scene = task.scenes(a, b, shape, columns, balls, strength)
        metrics, batch = episode.rollout(
            params[0],
            tables,
            x,
            scene,
            shape,
            "train",
            cfg["sensor"],
            aux=cfg["aux"],
            weights=cfg.get("weights", task.WEIGHTS) if weights is None else weights,
        )
        value = policy.net(params[1], batch.features)
        adv = advantages(batch.reward, value, batch.done, cfg["gamma"], cfg["lambda"])
        target = value + adv
        valid = jnp.broadcast_to(batch.valid[..., None], adv.shape).astype(jnp.float32)
        weights = valid / jnp.maximum(1.0, valid.sum())
        centered = adv - jnp.sum(weights * adv)
        advantage = centered * jax.lax.rsqrt(jnp.sum(weights * centered**2) + 1e-6)
        items = jax.tree.map(
            flatten, (batch.obs, batch.features, batch.action, batch.logp, advantage, target, valid)
        )
        # Shuffle valid and masked agent decisions together; masks also gate the minibatch losses.
        indices = jax.vmap(lambda key: jax.random.permutation(key, count))(
            jax.random.split(k, epochs)
        )
        indices = indices.reshape(epochs * mini, -1)

        def minibatch(state, index):
            actor, critic, ast, vst = state
            obs, features, u, logp, adv, returns, mask = (v[index] for v in items)
            w = mask / jnp.maximum(mask.sum(), 1.0)
            (loss, stats), grad = jax.value_and_grad(policy_loss, has_aux=True)(
                actor, obs, u, logp, adv, w, cfg["clip"], cfg["entropy"]
            )

            def regress(critic):
                return jnp.sum(
                    w * optax.huber_loss(policy.net(critic, features), returns, delta=5.0)
                )

            error, vg = jax.value_and_grad(regress)(critic)
            da, ast = actor_opt.update(grad, ast)
            dv, vst = value_opt.update(vg, vst)
            stats.update(critic=error, actor=loss, gradient=optax.tree.norm(grad))
            return (
                optax.apply_updates(actor, da),
                optax.apply_updates(critic, dv),
                ast,
                vst,
            ), stats

        params, stats = jax.lax.scan(minibatch, params, indices)
        stats = jax.tree.map(jnp.mean, stats)
        stats.update(
            reward=(batch.reward * weights).sum(),
            valid=batch.valid.mean(),
            clean=metrics["clean"].mean(),
        )
        return params, stats

    val = task.scenes(jax.random.key(80317), cfg["validation"], shape, 10, 2, 0.5)

    @jax.jit
    def validate(actor):
        metrics, _ = episode.rollout(
            actor, tables, jax.random.key(0), val, shape, "evaluate", cfg["sensor"]
        )
        names = [
            "success",
            "close_formation",
            "clean",
            "column",
            "ball",
            "stable",
            "slot_error",
            "motor_change",
            "reward",
            "laplacian",
        ]
        res = {name: metrics[name].mean() for name in names}
        res["score"] = (
            res["success"]
            + 0.08 * res["close_formation"]
            - 0.25 * res["slot_error"]
            - 0.30 * res["motor_change"]
        )
        return res

    return init, update, validate


def curriculum(cfg, i):
    """Return column count, active throw count and randomization strength."""
    warm, static = cfg["curriculum"]
    if i <= warm:
        return 0, 0, 0.0
    if i <= static:
        return 10, 0, cfg["randomization"] * 0.5
    return 10, 2, cfg["randomization"]


def validation_steps(cfg):
    """Schedule a fixed number of checkpoints even for a 2.5-update interval."""
    updates = cfg["updates"]
    interval = cfg["validate_every"]
    return set(np.ceil(np.arange(0, updates, interval)).astype(int)) | {updates}


def train(root, cfg, tables, seeds):
    """Train MAPPO with one physical rollout per optimizer round."""
    init, update, validate = create(cfg, tables)
    run(root, cfg, tables, seeds, init, update, validate)


def run(root, cfg, tables, seeds, init, update, validate, prior=None):
    """Log training and deterministic validation, retaining only score winners."""
    for seed in seeds:
        params = init(seed)
        key = jax.random.key(seed + 1024)
        wall = time.perf_counter
        directory = Path(root) / str(seed)
        logger = Log(
            directory,
            dict(training=cfg, seed=seed, tables=tables, device=jax.devices()[0].device_kind),
        )
        start = wall()
        update.lower(params, key, 0, 0, 0.0).compile()
        validate.lower(params[0]).compile()
        compiled = wall() - start
        print("compiled", compiled, flush=True)
        train_s = val_s = 0.0
        best = -np.inf
        effective = 0.0
        ledger = []
        limit = cfg["updates"] * cfg["batch"] * task.STEPS
        prefix_best = -np.inf
        scheduled = validation_steps(cfg)
        for i in range(cfg["updates"] + 1):
            stats = {}
            if i > 0:
                columns, balls, noise = curriculum(cfg, i)
                t = wall()
                params, info = update(params, jax.random.fold_in(key, i), columns, balls, noise)
                info = jax.device_get(info)
                train_s += wall() - t
                effective += float(info["valid"]) * task.H * cfg["batch"]
                if i == 1 or i % cfg["log_every"] == 0 or i == cfg["updates"]:
                    stats.update(
                        {"train/" + k: x for k, x in info.items()}, columns=columns, balls=balls
                    )
            if i in scheduled:
                t = wall()
                score = jax.device_get(validate(params[0]))
                val_s += wall() - t
                stats.update({"val/" + name: x for name, x in score.items()})
                ledger.append(
                    dict(
                        step=i,
                        train_s=train_s,
                        validate_s=val_s,
                        **{k: float(x) for k, x in score.items()},
                    )
                )
                if float(score["score"]) > best:
                    # Keep only a prefix winner if charging all model samples changes selection.
                    if prior and i * cfg["batch"] * task.STEPS + prior["frames"] > limit:
                        if np.isfinite(prefix_best) and not (directory / "capped.npz").exists():
                            shutil.copyfile(directory / "best.npz", directory / "capped.npz")
                    else:
                        prefix_best = float(score["score"])
                    best = float(score["score"])
                    logger.checkpoint(params[0], i, best)
            if stats:
                if not np.isfinite(list(stats.values())).all():
                    raise FloatingPointError(stats)
                logger.write(
                    i,
                    dict(
                        **stats,
                        train_s=train_s,
                        val_s=val_s,
                        frames=i * cfg["batch"] * task.STEPS,
                        effective=effective,
                    ),
                )
        with (directory / "validation.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=ledger[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(ledger)
        logger.writer.close()
        (directory / "timing.json").write_text(
            json.dumps(
                dict(
                    compile_s=compiled,
                    train_s=train_s,
                    validate_s=val_s,
                    frames=cfg["batch"] * cfg["updates"] * task.STEPS,
                    effective_decisions=round(effective),
                    **({"world": prior} if prior else {}),
                ),
                indent=2,
            )
            + "\n"
        )
