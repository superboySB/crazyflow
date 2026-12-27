"""Train a shared decentralized policy with a central critic on the upstream simulator."""

import argparse
import json
import time

import jax
import jax.numpy as j
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.record_writer import RecordWriter

from . import learner, policy
from .source import REV, resolve
from .world import World

VALIDATION_KEY = 172978
VAL = ("quality", "within20", "survival", "final_error", "error")
STAT = (
    "error",
    "terminal",
    "within20",
    "paper_reward",
    "act",
    "loss",
    "critic",
    "kl",
    "clip",
    "lr",
    "std",
)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def log(writer, tag, step, data):
    items = [Summary.Value(tag=tag + "/" + key, simple_value=float(v)) for key, v in data.items()]
    writer.write(
        Event(wall_time=time.time(), step=step, summary=Summary(value=items)).SerializeToString()
    )
    writer.flush()


def train(c, w, init, update, validate, first, validation, seed):
    dest = resolve(c["out"]) / str(seed)
    dest.mkdir(parents=True, exist_ok=False)
    directory = dest / "tensorboard"
    directory.mkdir()
    writer = RecordWriter((directory / f"events.out.tfevents.{int(time.time())}.marl").open("wb"))
    writer.write(Event(wall_time=time.time(), file_version="brain.Event:2").SerializeToString())
    cfg = dict(
        c,
        seed=seed,
        jax=jax.__version__,
        device=jax.devices()[0].device_kind,
        official=REV,
        world=w.cfg,
        validation_key=VALIDATION_KEY,
    )
    dump(dest / "config.json", cfg)
    key, k1, k2 = jax.random.split(jax.random.PRNGKey(seed), 3)
    params, opt = init(k1)
    s = first(k2)
    results = dict(history=[], best=None)
    elapsed = 0.0
    start = time.monotonic()
    sample = c["envs"] * c["horizon"] * c["chunks"]
    try:
        for step in range(c["iterations"] + 1):
            if step:
                t = time.monotonic()
                key, ka, kb = jax.random.split(key, 3)
                pool = first(ka)
                params, opt, s, logs = update(
                    params, opt, s, kb, pool, j.array((step - 1) / c["iterations"], dtype=j.float32)
                )
                stats = np.asarray(logs)
                elapsed += time.monotonic() - t
                if not np.isfinite(stats).all():
                    raise FloatingPointError(stats)
                values = dict(
                    zip(STAT, stats.tolist(), strict=True), steps=sample * step, elapsed_s=elapsed
                )
                log(writer, "train", step, values)
                if step <= 3 or step % 10 == 0:
                    print(
                        seed,
                        step,
                        "train",
                        round(elapsed, 2),
                        "error/term/near/R",
                        np.round(stats[:4], 4),
                        "KL",
                        round(float(stats[7]), 4),
                        "env/s",
                        round(sample * step / elapsed),
                    )
            if step in (0, 1, 5, 10, c["iterations"]) or step % c["every"] == 0:
                scores = np.asarray(validate(params[0], validation))
                if not np.isfinite(scores).all():
                    raise FloatingPointError(scores)
                data = dict(zip(VAL, scores.tolist(), strict=True))
                log(writer, "validation", step, data)
                data.update(step=step, train_s=elapsed, wall_s=time.monotonic() - start)
                results["history"].append(data)
                if results["best"] is None or data["quality"] > results["best"]["quality"]:
                    results["best"] = data.copy()
                    policy.save(dest / "best.npz", params[0], step, c["mode"], c["quads"])
                dump(dest / "selection.json", results)
                print(
                    seed,
                    step,
                    "val",
                    np.round(scores, 4),
                    "best",
                    results["best"]["step"],
                    "wall",
                    round(data["wall_s"], 2),
                )
    finally:
        writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="outputs/runs/residual")
    p.add_argument("--mode", choices=["residual", "plain", "ippo", "free"], default="residual")
    p.add_argument("--objective", choices=["track", "paper"], default="track")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    p.add_argument("--quads", type=int, default=2)
    p.add_argument("--envs", type=int, default=8192)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--episode", type=int, default=3072)
    p.add_argument("--validation", type=int, default=512)
    p.add_argument("--duration", type=int, default=2000)
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=128)
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--gae", type=float, default=0.98)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=0.00028)
    p.add_argument("--sigma", type=float, default=0.21)
    c = vars(p.parse_args())
    if c["envs"] * c["chunks"] * c["horizon"] % c["minibatches"]:
        p.error("Sample size must be divisible by the number of minibatches.")
    if c["mode"] == "ippo":
        if c["chunks"] != 1:
            p.error("IPPO uses one actor rollout per update.")
        c.update(objective="paper", sigma=1.0, gae=0.95, lr=0.0004, epochs=8)
    print(jax.devices(), c)
    w = World(c["quads"], free=c["mode"] == "free")
    if c["mode"] == "ippo":
        from . import ippo

        init, update = ippo.build(w, c)
    else:
        init, update = learner.build(w, c)
    first = jax.jit(lambda k: w.batch(k, c["envs"]))
    validation = jax.jit(lambda k: w.batch(k, c["validation"]))(jax.random.PRNGKey(VALIDATION_KEY))
    validate = learner.validation(w, c)
    for seed in c["seeds"]:
        train(c, w, init, update, validate, first, validation, seed)


if __name__ == "__main__":
    main()
