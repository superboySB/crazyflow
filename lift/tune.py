"""Post-training cross-entropy method on 12 feedback gains and four correction scales."""

import argparse
import time

import jax
import jax.numpy as j
import numpy as np
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.summary.writer.record_writer import RecordWriter

from . import learner, policy
from .control import DEFAULT
from .source import resolve
from .train import VAL, VALIDATION_KEY, dump, log
from .world import World

BASE = np.array([*DEFAULT, *policy.SCALE], dtype=np.float32)
SPREAD = np.array(
    [0.24, 0.22, 0.30, 0.25, 0.24, 0.25, 0.22, 0.20, 0.25, 0.26, 0.35, 0.09, 0.20, 0.18, 0.18, 0.18]
)
LOW = np.array(
    [1.0, 1.0, 2.0, 0.35, 2.0, 1.0, 80.0, 10.0, 2.0, 0.1, 0.02, 0.33, 0.12, 0.06, 0.06, 0.06]
)
HIGH = np.array(
    [12.0, 9.0, 22.0, 8.0, 28.0, 14.0, 680.0, 70.0, 24.0, 0.74, 0.80, 0.72, 0.65, 0.42, 0.42, 0.5]
)


def candidates(z):
    return np.clip(BASE * np.exp(z * SPREAD), LOW, HIGH).astype(np.float32)


def scorer(w, c):
    @jax.jit
    def run(actor, key, gains):
        m, b = c["groups"], c["batch"]
        source = w.batch(key, b)
        states = jax.tree.map(lambda x: j.tile(x, (m,) + (1,) * (x.ndim - 1)), source)
        params = j.repeat(gains, b, axis=0)

        def body(carry, _):
            s, alive = carry
            u = policy.corrected(actor, w.observe(s), params)
            nxt, r, done = w.advance(s, u)
            alive = alive & (~done) & j.isfinite(r) & j.all(j.isfinite(nxt.obs), -1)
            d = j.where(alive, j.minimum(learner.distance(nxt), 3.0), 3.0)
            return (nxt, alive), d

        (_, alive), d = jax.lax.scan(body, (states, j.ones(m * b, bool)), None, length=c["horizon"])
        late = d[-250:].mean(0)
        quality = 2.0 * (alive & (late < 0.2)) + alive + j.exp(-4.0 * late) - 0.5 * d.mean(0)
        return quality.reshape((m, b)).mean(-1)

    return run


def fit(w, runner, validate, initial, c, seed):
    source = resolve(c["root"]) / str(seed) / "best.npz"
    actor, step, mode, n = policy.load(source)
    if n != w.n or mode != "residual":
        raise ValueError("Tuning requires the shared residual network")
    target = resolve(c["out"]) / str(seed)
    target.mkdir(parents=True, exist_ok=False)
    dump(
        target / "config.json",
        dict(
            c,
            seed=seed,
            parent_step=step,
            validation_key=VALIDATION_KEY,
            jax=jax.__version__,
            device=jax.devices()[0].device_kind,
        ),
    )
    folder = target / "tensorboard"
    folder.mkdir()
    writer = RecordWriter((folder / f"events.out.tfevents.{int(time.time())}.cem").open("wb"))
    writer.write(Event(wall_time=time.time(), file_version="brain.Event:2").SerializeToString())
    rng = np.random.default_rng(seed + 8069)
    center = np.zeros(16)
    std = np.ones(16)
    result = dict(history=[], best=None)
    start = time.monotonic()
    for it in range(c["iterations"] + 1):
        gain = BASE
        if it:
            noise = rng.normal(size=(c["groups"], 16))
            z = center + std * noise
            z[0] = center
            z[1] = 0.0
            score = np.asarray(
                runner(
                    actor,
                    jax.random.fold_in(jax.random.PRNGKey(93105 + seed), it),
                    j.array(candidates(z)),
                )
            )
            elite = z[np.argsort(-score)[: c["elite"]]]
            center = 0.8 * elite.mean(0) + 0.2 * center
            std = np.clip(0.7 * elite.std(0) + 0.3 * std, 0.10, 1.2)
            gain = candidates(center)
            log(
                writer,
                "search",
                it,
                dict(
                    mean=score.mean(),
                    base=score[1],
                    best=score.max(),
                    steps=it * c["groups"] * c["batch"] * c["horizon"],
                ),
            )
        tuned = (actor, j.array(gain))
        metrics = np.asarray(validate(tuned, initial))
        if not np.all(np.isfinite(metrics)):
            raise FloatingPointError(metrics)
        row = dict(zip(VAL, metrics.tolist(), strict=True))
        log(writer, "validation", it, row)
        row.update(step=it, gains=gain.tolist(), wall_s=time.monotonic() - start)
        result["history"].append(row)
        if result["best"] is None or row["quality"] > result["best"]["quality"]:
            result["best"] = row.copy()
            policy.save(target / "best.npz", tuned, it, "tuned", n)
        dump(target / "selection.json", result)
        print(
            seed,
            it,
            "validation",
            np.round(metrics, 4),
            "best",
            result["best"]["step"],
            "wall",
            round(row["wall_s"], 2),
        )
    writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="release/residual")
    p.add_argument("--out", default="outputs/runs/tuned")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    p.add_argument("--quads", type=int, default=2)
    p.add_argument("--groups", type=int, default=48)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--horizon", type=int, default=1250)
    p.add_argument("--iterations", type=int, default=12)
    p.add_argument("--elite", type=int, default=8)
    p.add_argument("--validation", type=int, default=512)
    p.add_argument("--duration", type=int, default=2000)
    c = vars(p.parse_args())
    if not (2 <= c["elite"] < c["groups"]):
        p.error("Require 2 <= elite < groups")
    w = World(c["quads"])
    run = scorer(w, c)
    initial = jax.jit(lambda k: w.batch(k, c["validation"]))(jax.random.PRNGKey(VALIDATION_KEY))
    validate = learner.validation(w, dict(c, mode="tuned"))
    for seed in c["seeds"]:
        fit(w, run, validate, initial, c, seed)


if __name__ == "__main__":
    main()
