"""Evaluate deterministic actions on paired worlds with the Crazyflow plant."""

import csv
import hashlib
import json
import time

import jax
import numpy as np

from . import episode, policy, task
from .log import read

SEED = 680411
# Columns, balls, reset/airframe/wind amplitude, horizontal ball speed, formation.
SUITES = {
    "open": (0, 0, 0.0, 1.0, "triangle"),
    "columns": (10, 0, 0.0, 1.0, "triangle"),
    "throws": (0, 2, 0.0, 1.0, "triangle"),
    "mixed": (10, 2, 0.0, 1.0, "triangle"),
    "wind": (10, 2, 1.0, 1.0, "triangle"),
    "dense": (16, 2, 1.5, 1.5, "triangle"),
    "square": (10, 2, 1.0, 1.0, "square"),
    "tetragon": (10, 2, 1.0, 1.0, "tetragon"),
    "hexagon": (10, 2, 1.0, 1.0, "hexagon"),
}
MAIN = tuple(SUITES)[:6]
BASELINES = ("straight", "potential", "range-rule")
TRAINED = ("full", "stencil", "original", "wide", "ultra", "selected", "mabptt")
SEEDS = (31, 73, 211)
TEST_SIZE = 1024


def test_scene(name, n=TEST_SIZE):
    """Create an indexed holdout suite independently of training and validation."""
    key = jax.random.fold_in(jax.random.key(SEED), list(SUITES).index(name))
    scene = task.scenes(key, n, SUITES[name][-1], *SUITES[name][:-1])
    if name == "dense":
        jitter = jax.random.uniform(
            jax.random.fold_in(key, 100), scene.columns.shape, minval=-0.1, maxval=0.1
        )
        scene = scene._replace(columns=scene.columns + jitter)
    return scene


def table(path):
    """Load a numeric experiment ledger from its CSV representation."""
    with path.open() as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def digest(path):
    """Compute the artifact digest recorded beside the evaluation results."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(root, name, seed, tables):
    """Load a trained or fixed controller and verify its selection metadata."""
    sensor = "stencil" if name in ("stencil", "range-rule") else "full"
    if name in BASELINES:
        actor = policy.networks(0)[0]
        method = "potential" if name == "range-rule" else name
        return actor, tables, sensor, method, dict(step=0)
    directory = root / name / str(seed)
    history = table(directory / "validation.csv")
    chosen = max(history, key=lambda row: row["score"])
    path = directory / "best.npz"
    actor, meta = read(path)
    cfg = meta["training"]
    if history[-1]["step"] != cfg["updates"] or seed != meta["seed"]:
        raise ValueError(f"Unfinished run or wrong seed: {path}")
    with np.load(path, allow_pickle=False) as data:
        if int(data["step"]) != chosen["step"] or float(data["result"]) != chosen["score"]:
            raise ValueError(f"Selection mismatch: {path}")
    record = dict(
        step=int(chosen["step"]),
        score=chosen["score"],
        sha256=digest(path),
        timing=json.loads((directory / "timing.json").read_text()),
    )
    return actor, meta["tables"], cfg["sensor"], "rl", record


def aggregate(metrics):
    """Count booleans and average finite real-valued episode measurements."""
    result = {}
    for name, v in metrics.items():
        if not np.isfinite(v).all():
            raise FloatingPointError(name)
        if v.dtype.kind == "b":
            result[name] = int(v.sum())
        elif name == "terms":
            result[name] = v.mean(0, dtype=np.float64).tolist()
        else:
            result[name] = float(v.mean(dtype=np.float64))
    result["episodes"] = len(metrics["success"])
    return result


def evaluate(args, tables):
    """Evaluate matched scenes and save both summaries and per-episode arrays."""
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    kernels = {}

    def benchmark(actor, plant, sensor, method, scene, name):
        shape = SUITES[name][-1]
        key = (shape, sensor, method, json.dumps(plant))
        if key not in kernels:

            @jax.jit
            def run(net, world):
                return episode.rollout(
                    net, plant, jax.random.key(0), world, shape, "evaluate", sensor, method
                )[0]

            kernels[key] = run
        return jax.device_get(kernels[key](actor, scene))

    worlds = {s: test_scene(s, args.count) for s in SUITES}
    for name in args.groups:
        seeds = [0] if name in BASELINES else args.seeds
        cases = tuple(SUITES) if name in ("full", "mabptt") else MAIN
        rows = []
        payload = {}
        t = time.perf_counter()
        for seed in seeds:
            actor, plant, sensor, method, metadata = load_run(args.root, name, seed, tables)
            fields = {}
            for suite in cases:
                m = benchmark(actor, plant, sensor, method, worlds[suite], suite)
                # All resets are identical for an empty undisturbed corridor.
                if suite == "open":
                    m = {k: x[:1] for k, x in m.items()}
                m["buffered"] = (
                    m["close_formation"]
                    & (m["column_min"] >= 0.22)
                    & (m["ball_min"] >= 0.22)
                    & (m["pair_min"] >= 0.4)
                )
                fields[suite] = aggregate(m)
                if not SUITES[suite][0]:
                    fields[suite].pop("column_min")
                if not SUITES[suite][1]:
                    fields[suite].pop("ball_min")
                print(
                    name,
                    seed,
                    suite,
                    fields[suite]["success"],
                    fields[suite]["episodes"],
                    f"slot={fields[suite]['slot_error']:.5f}",
                    flush=True,
                )
                for k in (
                    "success",
                    "clean",
                    "buffered",
                    "column",
                    "ball",
                    "formed",
                    "stable",
                    "slot_error",
                    "column_min",
                    "ball_min",
                    "pair_min",
                    "min_y",
                    "first_s",
                    "motor_change",
                    "final_cost",
                    "reward",
                    "max_x",
                ):
                    payload[f"{seed}_{suite}_{k}"] = m[k]
            rows.append(dict(seed=seed, suites=fields, **metadata))
        result = dict(
            name=name,
            sensor=sensor,
            test_seed=SEED,
            test_size=args.count,
            controller=method,
            backend=jax.default_backend(),
            rows=rows,
        )
        (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        np.savez_compressed(out / f"{name}.npz", **payload)
        print(name, round(time.perf_counter() - t, 2), "seconds", flush=True)
