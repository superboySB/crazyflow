"""Paired deterministic test. Checkpoints are selected before any test flight."""

import csv
import json
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import loop, measure, net, plant, task


def scenario(key, n, name, level):
    if level in task.LEVELS:
        return loop.scene(key, n, name, level)
    # Hold initial states fixed across isolated factors and the combined stress test.
    s = loop.scene(key, n, name, "stress")
    return s._replace(
        factors=s.factors if level == "vehicle" else j.ones_like(s.factors),
        bias=s.bias if level == "wind" else j.zeros_like(s.bias),
        amplitude=s.amplitude if level == "wind" else j.zeros_like(s.amplitude),
        delay=s.delay if level == "delay" else j.zeros_like(s.delay),
    )


def key_for(seed, name):
    return jax.random.fold_in(jax.random.key(seed), task.NAMES.index(name))


def unique(level, name, n):
    return 1 if level == "nominal" and name in task.DETERMINISTIC else n


def get_actor(source):
    path = Path(source)
    path = path / "best.npz" if path.is_dir() else path
    name = path.parent.name if path.name == "best.npz" else path.stem
    method, p = net.load(path)
    return name, method, p


def run(a):
    out = Path(a.out)
    out.mkdir(exist_ok=True, parents=True)
    model = plant.setup(a.model_params, a.controller_params)
    actors = [("fixed", "ppo", None)] + [get_actor(t) for t in a.actors]
    if len({n for n, m, p in actors}) != len(actors):
        raise ValueError("Each model needs a unique name")
    levels = task.LEVELS + (("initial", "vehicle", "wind", "delay") if a.isolate else ())
    delays = (0, 20, 40, 60, 80, 100, 120, 160) if a.latency else ()
    buffer = max(3, 1 + max(delays, default=0) // (2 * task.TICKS))
    (out / "test.json").write_text(json.dumps(vars(a), indent=2) + "\n")

    @lru_cache(None)
    def simulator(method):
        return jax.jit(lambda s, actor: measure.fly(model, s, actor, method, buffer=buffer))

    rows = []
    cols = None
    payload = {}
    for name in task.NAMES:
        key = key_for(a.seed, name)
        scenes = {level: scenario(key, a.envs, name, level) for level in levels}
        stress = scenes["stress"]
        for ms in delays:
            lag = j.full_like(stress.delay, ms // (2 * task.TICKS))
            scenes[f"lag{ms}"] = stress._replace(delay=lag)
        batch = jax.tree.map(lambda *xs: j.concatenate(xs), *scenes.values())
        for label, method, actor in actors:
            stats = jax.device_get(simulator(method)(batch, actor))
            cols = sorted(stats)
            for i, level in enumerate(scenes):
                count = unique(level, name, a.envs)
                subset = slice(i * a.envs, i * a.envs + count)
                values = np.stack([stats[k][subset] for k in cols], -1)
                if not np.isfinite(values).all():
                    raise ValueError((level, name, label))
                payload[f"{label}/{name}/{level}"] = values
                rows.append(
                    dict(
                        actor=label,
                        task=name,
                        level=level,
                        n=count,
                        **dict(zip(cols, values.mean(0), strict=True)),
                        p95_flight=np.percentile(stats["error"][subset], 95),
                    )
                )
        print(name, len(scenes), "levels", len(actors), "policies", flush=True)
    with (out / "metrics.csv").open("w") as f:
        csv_out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        csv_out.writeheader()
        csv_out.writerows(rows)
    np.savez_compressed(out / "flights.npz", columns=cols, **payload)
    for label, _, _ in actors:
        group = [r for r in rows if r["actor"] == label and r["level"] in task.LEVELS]
        print(label, *(f"{k}={np.mean([r[k] for r in group]):.6f}" for k in cols))
