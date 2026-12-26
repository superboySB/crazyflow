"""Fixed-split evaluation and ablation of the learned guidance policy."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from . import flight, learning, task

# Predeclared suite IDs keep the splits independent of execution order.
SUITES = {"nominal": 0.0, "jitter": 1.0, "stress": 1.75, "rotated": 1.0, "grid": 0.0, "vector": 1.0}


def conditions(name, seed, count):
    key = jax.random.fold_in(jax.random.key(seed), list(SUITES).index(name))
    a, b = jax.random.split(key)
    scene = task.scenes(a, count, SUITES[name], rotate=name == "rotated")
    if name == "grid":
        scene = task.random_cylinders(b, scene)
    return scene


def load(checkpoint):
    net, meta = learning.read(checkpoint)
    with np.load(checkpoint, allow_pickle=False) as d:
        theta = jnp.asarray(d["p6"])
        print(f"Selected guidance update {int(d['step'])}")
    return net, meta["tables"], theta


def collect(metrics, mask):
    sel = {k: v[mask] for k, v in metrics.items()}
    n = int(mask.sum())
    counts = {"episodes": n}
    if n:
        counts.update({k: int(v.sum()) for k, v in sel.items() if v.dtype.kind == "b"})
        counts.update({k: round(float(v.mean()), 7) for k, v in sel.items() if v.dtype.kind != "b"})
    return counts


def evaluate(args):
    if args.per_scene < 1:
        raise ValueError("--per-scene must be at least 1")
    net, tables, theta = load(args.checkpoint)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    result = {
        "seed": args.seed,
        "per_scene": args.per_scene,
        "backend": jax.default_backend(),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "suites": {},
    }

    def run(scene, theta, vector):
        weights = jnp.tile(theta, (scene.target.shape[0], 1))
        s = flight.rollout(net, tables, weights, scene, vector=vector)
        return flight.summary(s)

    benchmark = jax.jit(run, static_argnums=2)
    for suite in [*SUITES, "untrained_guidance"]:
        name = "stress" if suite == "untrained_guidance" else suite
        active = jnp.zeros_like(theta) if suite == "untrained_guidance" else theta
        count = 4 if name == "nominal" else 4 * args.per_scene
        scene = conditions(name, args.seed, count)
        stats = jax.device_get(benchmark(scene, active, name == "vector"))
        if not all(np.isfinite(v).all() for v in stats.values()):
            raise FloatingPointError(f"Nonfinite result for {suite}")
        mask = np.ones(count, dtype=bool)
        report = {"all": collect(stats, mask)}
        for i, label in enumerate(task.SCENES):
            report[label] = collect(stats, np.arange(count) % 4 == i)
        if name == "grid":
            delta = scene.agents[:, :, None, :2] - scene.cylinders[:, None]
            ok = np.asarray(task.norm(delta).min((1, 2)) >= 0.17)
            report["initially_clear"] = collect(stats, ok)
        result["suites"][suite] = report
        print(suite, report["all"])
    (out / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
