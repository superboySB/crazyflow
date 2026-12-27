"""Train the official DGPPO actor and two critics and select on fresh worlds."""

import csv
import json
import time

import jax
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import runtime as rt


class Log:
    def __init__(self, folder):
        self.tb = EventFileWriter(str(folder / "tensorboard"))

    def write(self, i, values):
        items = [Summary.Value(tag=k, simple_value=float(v)) for k, v in values.items()]
        self.tb.add_event(
            Event(wall_time=time.time(), step=i, summary=Summary(value=items))
        )
        self.tb.flush()


def snapshot(path, algo, i, score):
    """Store all three original parameter trees as arrays, without executable objects."""
    weights = (
        algo.policy_train_state.params,
        algo.Vl_train_state.params,
        algo.Vh_train_state.params,
    )
    arrays = {f"v{k}": np.asarray(x) for k, x in enumerate(jax.tree.leaves(weights))}
    np.savez_compressed(path, step=i, score=score, **arrays)


def restore(path, algo):
    fields = ["policy_train_state", "Vl_train_state", "Vh_train_state"]
    tree = tuple(getattr(algo, attr).params for attr in fields)
    with np.load(path, allow_pickle=False) as saved:
        layers = [saved[f"v{k}"] for k in range(len(jax.tree.leaves(tree)))]
        for old, x in zip(jax.tree.leaves(tree), layers, strict=True):
            if old.shape != x.shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid network in {path}")
        for name, x in zip(
            fields, jax.tree.unflatten(jax.tree.structure(tree), layers), strict=True
        ):
            state = getattr(algo, name)
            setattr(algo, name, state.replace(params=jax.device_put(x)))
        return int(saved["step"]), float(saved["score"])


def run(folder, cfg, seed):
    n = cfg["worlds"]
    if min(n, cfg["updates"], cfg["check_every"], cfg["minibatch"]) < 1:
        raise ValueError("World, update and minibatch counts must be positive")
    if cfg["initialize"] not in ("published", "scratch"):
        raise ValueError("Invalid initialization")
    env = rt.environment(reward=cfg.get("reward"))
    steps = env.max_episode_steps
    if n * steps % cfg["minibatch"] or cfg["minibatch"] % steps:
        raise ValueError("Use whole episodes in every minibatch")
    np.random.seed(seed)
    algo = rt.controller(env, seed, cfg)
    validate = rt.eval_fn(rt.environment(), algo)
    val_keys = rt.keys(rt.VAL, cfg["validation"])
    key = jax.random.PRNGKey(1024 + seed)
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(
        config=cfg, seed=seed, device=jax.devices()[0].device_kind, horizon=steps
    )
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    log = Log(folder)
    start = time.perf_counter()
    best = float("-inf")
    times = []
    ledger = []
    elapsed = 0.0
    warmup = 0.0
    for i in range(cfg["updates"] + 1):
        entry = {}
        if i:
            t = time.perf_counter()
            world_keys = jax.random.split(jax.random.fold_in(key, i), n)
            roll = algo.collect(algo.params, world_keys)
            stats = algo.update(roll, i - 1)
            reward = roll.rewards.sum(-1).mean()
            safe = (roll.costs.max((1, 2, 3)) < 0.0).mean()
            stats, reward, safe = jax.device_get((stats, reward, safe))
            del roll
            dt = time.perf_counter() - t
            if i == 1:
                warmup = dt
            elapsed += dt
            times.append(dt)
            claimed = jax.devices()[0].memory_stats() or {}
            entry = dict(
                stats,
                peak_bytes=claimed.get("peak_bytes_in_use", 0),
                train_reward=reward,
                train_safe=safe,
                train_seconds=elapsed,
                seconds_per_step=dt,
            )
            invalid = any(
                "has_nan" in key and bool(value) for key, value in stats.items()
            )
            if invalid or not np.isfinite(list(entry.values())).all():
                raise FloatingPointError(entry)
            if i <= 3 or i % 10 == 0:
                print(
                    "train",
                    seed,
                    i,
                    "s",
                    round(dt, 4),
                    "reward",
                    round(float(reward), 5),
                    "safe",
                    round(float(safe), 4),
                    flush=True,
                )
        if i % cfg["check_every"] == 0 or i == cfg["updates"]:
            actual = jax.device_get(validate(algo.params["policy"], val_keys))
            row = rt.summarize(actual)
            score = row["score"]
            if score > best:
                best = score
                snapshot(folder / "best.npz", algo, i, best)
            entry.update({"val/" + k: v for k, v in row.items()})
            wall = time.perf_counter() - start
            ledger.append(dict(step=i, wall_seconds=wall, train_seconds=elapsed, **row))
            print(
                "val",
                seed,
                i,
                "wall",
                round(wall, 2),
                {
                    k: round(row[k], 5)
                    for k in (
                        "success",
                        "team_safe",
                        "delivered",
                        "settled",
                        "distance",
                        "reward",
                        "score",
                    )
                },
                flush=True,
            )
        if i <= 3 or i % 5 == 0 or i % cfg["check_every"] == 0 or i == cfg["updates"]:
            log.write(i, dict(frames=i * n * steps * 2, **entry))
    log.tb.close()
    with (folder / "validation.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=ledger[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    costs = dict(
        seconds_per_update=times,
        peak_bytes_in_use=entry.get("peak_bytes", 0),
        steps=cfg["updates"],
        frames=cfg["updates"] * n * steps * 2,
        validation_frames=len(ledger) * steps * cfg["validation"],
        total_s=time.perf_counter() - start,
        train_s=elapsed,
        first_update_s=warmup,
    )
    (folder / "timing.json").write_text(json.dumps(costs, indent=2) + "\n")
