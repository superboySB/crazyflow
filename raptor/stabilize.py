"""Post-training experiment for oscillations between native GRU updates."""

import argparse
import json
import shutil
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np
import optax
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

from . import official, plant
from .evaluate import read
from .reference import eight
from .train import optimizer, sample, where

SEEDS = (17, 43, 89)


def reset(p, w, s):
    x, _ = plant.initial(p, s.offset, s.attitude)
    return x, official.reset(w, len(s.wind)), j.zeros(len(s.wind), j.int32)


def rollout(w, p, s, start, carry, hz, steps):
    args = plant.physical(p, s.factors)
    period, r, phase = s.period, s.radius, s.phase

    def step(carry, _):
        x, state, k = carry
        t = k * (1.0 / hz)
        ref = eight(t, period, r, phase)
        new, raw = official.step(
            w,
            state,
            x.pos,
            plant.attitude(x),
            x.vel,
            x.omega,
            ref[:, :3],
            ref[:, 3:],
            0.0,
            hz // 100,
        )
        wind = s.wind * (
            0.65 + 0.35 * j.sin(t[:, None] * j.array([1.7, 2.3, 2.9]) + phase[:, None])
        )
        y = plant.advance(args, x, plant.rpm(p, raw), wind, 500 // hz, 500)
        future = eight(t + 1.0 / hz, period, r, phase)
        delta = y.pos - future[:, :3]
        error = j.sqrt(j.sum(delta**2, -1) + 1.0e-8)
        v = j.sqrt(j.sum((y.vel - future[:, 3:]) ** 2, -1) + 1.0e-7)
        spin = j.sum(y.omega**2, -1)
        tilt = j.sum(y.quat[:, :2] ** 2, -1)
        diff = (new.previous_action - state.previous_action) * 0.5
        tv = j.mean(j.abs(diff), -1) * hz
        change = j.mean(j.sqrt(diff**2 + 1.0e-8), -1) * hz
        cost = (
            error
            + 0.13 * v
            + 0.5 * j.sqrt(delta[:, 2] ** 2 + 1e-7)
            + 0.008 * spin
            + 0.13 * tilt
            + 0.025 * change
            + 0.05 * y.quat[:, 2] ** 2
        )
        fail = (error >= 1) | (y.pos[:, 2] <= 0.08) | (spin >= 900) | (tilt >= 0.8)
        y = where(fail, start, (y, new, k + 1))
        return y, j.stack([cost.mean(), error.mean(), tv.mean(), fail.mean()])

    next_state, hist = jax.lax.scan(jax.checkpoint(step), carry, None, length=steps)
    loss, error, tv, fail = hist.mean(0)
    return loss, (next_state, dict(error=error, tv=tv, fail=fail))


def run(a):
    out = a.out / f"hf-{a.seed}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(a), default=str, indent=2) + "\n")
    w = read(a.runs / f"random-{a.seed}/best.npz")
    p, _ = plant.load()
    opt = optimizer(a.steps, a.lr)
    state = opt.init(w)
    sample_train = jax.jit(lambda k: sample(k, a.envs, 1.0, True))
    initial = jax.jit(lambda w, s: reset(p, w, s))
    val = sample(jax.random.key(44921), 128, 1.0, True)
    val_clean = sample(jax.random.key(44922), 8, 0.0, True, True)

    def update_for(hz):
        @jax.jit
        def update(w, optim, s, start, c):
            def loss(w):
                return rollout(w, p, s, start, c, hz, a.horizon)

            (val, (y, stats)), grad = jax.value_and_grad(loss, has_aux=True)(w)
            updates, optim = opt.update(grad, optim, w)
            return optax.apply_updates(w, updates), optim, y, dict(loss=val, **stats)

        return update

    updates = {hz: update_for(hz) for hz in (100, 500)}

    @jax.jit
    def validation(w):
        report = {}
        score = 0.0
        for hz in (100, 500):
            for group, s in (("base", val_clean), ("perturbed", val)):
                x = reset(p, w, s)
                _, (_, stats) = rollout(w, p, s, x, x, hz, hz * 18)
                score += stats["error"] + 0.008 * stats["tv"] + 50 * stats["fail"]
                report.update({f"{hz}/{group}_{k}": v for k, v in stats.items()})
        return dict(score=score, **report)

    writer = EventFileWriter(str(out))
    start = time.perf_counter()
    best = float("inf")
    key = jax.random.key(a.seed + 3301)
    stats = {}
    for i in range(a.steps + 1):
        if i:
            if (i - 1) % 24 == 0:
                hz = 100 if ((i - 1) // 24) % 3 == 2 else 500
                s = sample_train(jax.random.fold_in(key, i))
                x = first = initial(w, s)
            w, state, x, stats = updates[hz](w, state, s, first, x)
        if i % 32 and i != a.steps:
            continue
        row = {"train/" + k: float(v) for k, v in stats.items()}
        if i % a.validate == 0 or i == a.steps:
            report = {k: float(v) for k, v in validation(w).items()}
            row.update({"valid/" + k: v for k, v in report.items()})
            if report["score"] < best:
                best = report["score"]
                (out / "best.json").write_text(json.dumps(dict(step=i, **report), indent=2) + "\n")
                np.savez(out / "best.npz", **jax.device_get(w))
        summary = Summary(value=[Summary.Value(tag=k, simple_value=v) for k, v in row.items()])
        writer.add_event(Event(wall_time=time.time(), step=i, summary=summary))
        writer.flush()
        row.update(step=i, seconds=round(time.perf_counter() - start, 3))
        with (out / "scores.jsonl").open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(i, row.get("valid/score"), row.get("train/loss"), row["seconds"], flush=True)
    writer.close()


def select(base):
    runs = {}
    for seed in SEEDS:
        path = base / f"hf-{seed}"
        cfg = json.loads((path / "config.json").read_text())
        rows = [json.loads(r) for r in (path / "scores.jsonl").read_text().splitlines()]
        best = json.loads((path / "best.json").read_text())
        assert (
            rows[-1]["step"] == cfg["steps"]
            and min(r["valid/score"] for r in rows if "valid/score" in r) == best["score"]
        )
        runs[path.name] = best["score"]
    run = min(runs, key=runs.get)
    shutil.copyfile(base / run / "best.npz", base / "actor.npz")
    (base / "selection.json").write_text(json.dumps(dict(chosen=run, scores=runs), indent=2) + "\n")
    print(run, runs)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--runs", type=Path, default=Path("release/runs"))
    arg.add_argument("--out", type=Path, default=Path("outputs/stability"))
    arg.add_argument("--steps", type=int, default=1536)
    arg.add_argument("--validate", type=int, default=192)
    arg.add_argument("--horizon", type=int, default=100)
    arg.add_argument("--envs", type=int, default=2048)
    arg.add_argument("--seed", type=int, choices=SEEDS, default=17)
    arg.add_argument("--lr", type=float, default=0.0001)
    arg.add_argument("--select", action="store_true")
    a = arg.parse_args()
    if a.select:
        select(a.out)
    else:
        run(a)
