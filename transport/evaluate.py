"""Replay paired independent episodes using the original task and policy."""

import csv
import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from . import guard
from . import runtime as rt
from .diagnose import audit
from .learn import restore


def evaluate(args):
    """Use one random key per world and keep per-episode evidence for reviewers."""
    args.output.mkdir(exist_ok=True, parents=True)
    rows = []
    test_seed = rt.TEST if args.feedback == "main" else guard.TEST
    keys = rt.keys(test_seed, args.count)
    gains = None
    if args.feedback != "main":
        args.output = args.output / args.feedback
        args.output.mkdir(exist_ok=True, parents=True)
    if args.feedback == "guard":
        selection = json.loads((args.root / "tuning/guard.json").read_text())
        gains = jnp.asarray(selection["gains"], dtype=jnp.float32)
    for scenario in args.scenarios:
        env = rt.environment(scenario)
        algo = rt.controller(env)
        original = algo.params["policy"]

        def single(actor, key):
            path = rt.test_rollout(
                env,
                guard.policy(algo, actor, gains),
                algo.init_rnn_state,
                key,
            )
            stats = rt.measurements(path)
            return dict(stats, **audit(path, env, stats))

        batched = jax.jit(jax.vmap(single, in_axes=(None, 0)))
        for group in args.groups:
            for seed in [0] if group == "official" else args.seeds:
                if group == "official":
                    step = 200000
                    actor = original
                    sha = "upstream.sha256"
                else:
                    checkpoint = args.root / group / str(seed) / "best.npz"
                    step, _ = restore(checkpoint, algo)
                    actor = algo.params["policy"]
                    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                pieces = [
                    jax.device_get(batched(actor, keys[i : i + args.parallel]))
                    for i in range(0, args.count, args.parallel)
                ]
                data = jax.tree.map(lambda *parts: np.concatenate(parts), *pieces)
                row = dict(
                    scenario=scenario,
                    group=group,
                    seed=seed,
                    step=step,
                    test_seed=test_seed,
                    worlds=args.count,
                    parallel=args.parallel,
                    backend=jax.default_backend(),
                    checkpoint=sha,
                    **rt.summarize(data),
                )
                np.savez_compressed(
                    args.output / f"{scenario}-{group}-{seed}.npz", **data
                )
                rows.append(row)
                print(
                    scenario,
                    group,
                    seed,
                    step,
                    {
                        k: round(row[k], 5)
                        for k in (
                            "success",
                            "team_safe",
                            "delivered",
                            "settled",
                            "missed",
                            "reward",
                            "score",
                        )
                    },
                    flush=True,
                )
        jax.clear_caches()
    with (args.output / "results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
