"""Held-out, paired 500 Hz Crazyflow evaluation; only actual positions enter the films."""

import itertools
import json

import jax
import jax.numpy as j
import numpy as np

from . import model, task
from . import network as nn
from .model import H

SUITES = ("nominal", "jitter", "wind", "stress")
TEST_KEY = 7726039
MODEL_KEY = 729193
METHODS = ("mappo", "mabptt", "mappo_wm")


def read(path):
    return json.loads(path.read_text())


def records(root):
    return {method: read(root / method / "history.json") for method in METHODS}


def best(rows, seed):
    return max((x for x in rows if x["seed"] == seed), key=lambda x: (x["success"], x["reward"]))


def budgets(root, seeds):
    """Validation frontier. Do not use any task test results for budget matching."""
    hist = records(root)
    cfg = {m: read(root / m / "config.json") for m in METHODS}
    full = {m: hist[m][-1]["elapsed_s"] + cfg[m]["model_s"] for m in METHODS}
    limit = min(full.values())
    base = cfg["mappo"]
    model_steps = read(root / "model" / "metrics.json")["agent_steps"]

    def per_seed(m, rule):
        records = []
        for row in hist[m]:
            elapsed = row["elapsed_s"] + cfg[m]["model_s"]
            agents = base["batch"] * H * 4
            cost = row["step"] * agents
            if m != "mappo":
                if rule == "amortized":
                    cost += model_steps / len(seeds)
                elif rule == "standalone":
                    cost += model_steps
            if rule == "wall" and elapsed > limit + 1e-6:
                continue
            if rule != "wall" and cost > agents * base["steps"]:
                continue
            records.append(row)
        if not records:
            return None
        chosen = [best(records, seed) for seed in seeds]
        return dict(
            last=records[-1]["step"],
            elapsed=records[-1]["elapsed_s"] + cfg[m]["model_s"],
            steps=[r["step"] for r in chosen],
            success=np.mean([r["success"] for r in chosen]),
            reward=np.mean([r["reward"] for r in chosen]),
        )

    return dict(
        total_seconds=full,
        common_seconds=limit,
        validation={
            budget: {m: per_seed(m, budget) for m in METHODS}
            for budget in ("full", "amortized", "standalone", "wall")
        },
    )


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(d))))
    p = (np.abs((signs * d).mean(-1)) >= abs(d.mean()) - 1.0e-10).mean()
    return dict(delta=d.tolist(), mean=d.mean(), std=d.std(ddof=1), two_sided_sign_flip=p)


def trace(net, s):
    pos, quat, margin, _ = task.fly(net, s, j.zeros((H, *s.start.shape)), "record")
    start = j.concatenate([s.start, j.ones_like(s.start[..., :1])], -1)
    xyz = j.concatenate([start, pos.reshape((-1, task.N, 3))])
    ori = j.concatenate(
        [j.zeros((1, task.N, 4)).at[..., 3].set(1.0), quat.reshape((-1, task.N, 4))]
    )
    unsafe = j.concatenate([j.array([False]), (margin < 0).any(-1).reshape(-1)])
    return xyz, ori, unsafe


def replay(nets, scenes, path):
    # Always seed index zero, episode zero. No ranking or cherry picking by test outcome.
    record = jax.jit(trace)
    names = SUITES[:3]
    trajectories = []
    for name in names:
        s = jax.tree.map(lambda x: x[:1], scenes[name])
        trajectories.append([record(nets[m][0], s) for m in METHODS[:2]])
    pos, quat, unsafe = (
        np.stack([[data[i] for data in pair] for pair in trajectories]) for i in range(3)
    )
    np.savez_compressed(
        path,
        pos=pos,
        quat=quat,
        violation=unsafe,
        dt=0.02,
        goals=np.stack([scenes[name].goals[0] for name in names]),
        boxes=np.stack([scenes[name].boxes[0] for name in names]),
        names=names,
        methods=["MAPPO", "MA-BPTT"],
    )


def evaluate(root, out, smoke=False):
    out.mkdir(parents=True, exist_ok=True)
    seeds = read(root / "mappo" / "config.json")["seeds"]
    configs = [read(root / m / "config.json") for m in METHODS]
    for key in ("steps", "batch", "interval", "valid", "valid_key", "seeds"):
        assert all(c[key] == configs[0][key] for c in configs)
    n = 8 if smoke else 256
    methods = METHODS
    timed = (root / "mabptt_time").is_dir()
    if timed:
        methods += ("mappo_520", "mabptt_time")
    extended = (root / "mappo_wm_long").is_dir()
    if extended:
        methods += ("mappo_wm_long",)
    nets = {m: [nn.load(root / m / str(seed) / "best.npz") for seed in seeds] for m in methods}
    scenes = {
        suite: task.scene(jax.random.fold_in(jax.random.key(TEST_KEY), i), n, suite)
        for i, suite in enumerate(SUITES)
    }
    stats = budgets(root, seeds)
    stats.update(seeds=seeds, seed=TEST_KEY, backend=jax.default_backend(), per_suite=n)
    val = model.collect(jax.random.key(MODEL_KEY), 64 if smoke else 1024)
    errors = jax.jit(model.score)(nn.load(root / "model" / "best.npz"), val)
    stats["model_test"] = dict(seed=MODEL_KEY, rmse_m=errors.tolist())
    results = {}
    flags = {
        key: np.empty((len(methods), len(seeds), len(SUITES) - 1, n), dtype=bool)
        for key in ("success", "safe", "reached", "pair", "obstacle", "bounds")
    }
    sim = jax.jit(task.evaluate)
    for mi, m in enumerate(methods):
        results[m] = []
        for si, (seed, net) in enumerate(zip(seeds, nets[m], strict=True)):
            row = {"seed": seed}
            for name, s in scenes.items():
                # Nominal contains only one distinct start, keep it out of random aggregates.
                arrays = jax.device_get(sim(net, s))
                if not all(np.isfinite(a).all() for a in arrays.values()):
                    raise ValueError("non-finite test measurements")
                if name == "nominal":
                    arrays = {k: a[:1] for k, a in arrays.items()}
                else:
                    for field, tensor in flags.items():
                        tensor[mi, si, SUITES.index(name) - 1] = arrays[field]
                row[name] = {
                    k: int(a.sum()) if a.dtype == bool else float(a.mean())
                    for k, a in arrays.items()
                }
            row["rate"] = sum(row[k]["success"] for k in SUITES[1:]) / (3 * n)
            row["mean_return"] = sum(row[k]["reward"] for k in SUITES[1:]) / 3.0
            results[m].append(row)
            print(m, seed, [row[k]["success"] for k in SUITES], row["rate"], flush=True)
    np.savez_compressed(
        out / "outcomes.npz", methods=methods, seeds=seeds, suites=SUITES[1:], **flags
    )
    stats["results"] = results
    stats["paired"] = {
        ref: {
            metric: paired(
                [r[metric] for r in results["mabptt"]], [r[metric] for r in results[ref]]
            )
            for metric in ("rate", "mean_return")
        }
        for ref in ("mappo", "mappo_wm")
    }
    if timed:
        upper = read(root / "mabptt_time" / "config.json")
        rows = read(root / "mabptt_time" / "history.json")
        used = [r for r in rows if r["elapsed_s"] + upper["model_s"] <= upper["cutoff_s"]]
        prefix = [x for x in read(root / "mappo" / "history.json") if x["step"] <= 520]
        stats["time_trial"] = {
            "mappo_seconds": prefix[-1]["elapsed_s"],
            "mappo_selected": [best(prefix, seed)["step"] for seed in seeds],
            "mabptt_seconds": used[-1]["elapsed_s"] + upper["model_s"],
            "mabptt_last": used[-1]["step"],
            "mabptt_selected": [best(used, seed)["step"] for seed in seeds],
            "paired": {
                field: paired(
                    [row[field] for row in results["mabptt_time"]],
                    [row[field] for row in results["mappo_520"]],
                )
                for field in ("rate", "mean_return")
            },
        }
    if extended:
        long = read(root / "mappo_wm_long" / "history.json")
        spec = read(root / "mappo_wm_long" / "config.json")
        stats["wm_trial"] = {
            "seconds": long[-1]["elapsed_s"] + spec["model_s"],
            "selected": [best(long, seed)["step"] for seed in seeds],
            "last": long[-1]["step"],
        }
    if timed:
        comparisons = {"mappo_full": "mappo"}
        if extended:
            comparisons["wm_trial"] = "mappo_wm_long"
        for key, other in comparisons.items():
            stats["time_trial"]["vs_" + key] = {
                field: paired(
                    [row[field] for row in results["mabptt_time"]],
                    [row[field] for row in results[other]],
                )
                for field in ("rate", "mean_return")
            }
    nn.report(out / "scores.json", stats)
    replay(nets, scenes, out / "traces.npz")
