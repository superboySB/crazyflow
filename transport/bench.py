"""Steady-state throughput for full deterministic evaluation rollouts."""

import json
import time

import jax
import numpy as np

from . import runtime as rt


def benchmark(args):
    """Separate throughput from training cost, use disjoint keys and synchronize the device."""
    env = rt.environment()
    algo = rt.controller(env)
    actor = algo.params["policy"]
    evaluate = rt.eval_fn(env, algo)
    rows = []
    for n in args.sizes:
        if n < 1:
            raise ValueError("Use positive batch sizes")
        keys = jax.random.split(jax.random.PRNGKey(120946), (6, n))
        executable = evaluate.lower(actor, keys[0]).compile()
        memory = executable.memory_analysis()
        times = []
        for batch in keys:
            jax.block_until_ready(batch)
            before = time.perf_counter()
            metrics = jax.device_get(executable(actor, batch))
            times.append(time.perf_counter() - before)
            rt.summarize(metrics)
        median = float(np.median(times[1:]))
        entry = dict(
            worlds=n,
            median_s=median,
            first_s=times[0],
            seconds=times[1:],
            frames_per_s=n * env.max_episode_steps / median,
            temp_bytes=memory.temp_size_in_bytes,
        )
        rows.append(entry)
        print("benchmark", entry, flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    result = dict(
        device=jax.devices()[0].device_kind,
        version=jax.__version__,
        horizon=env.max_episode_steps,
        runs=rows,
    )
    (args.output / "throughput.json").write_text(json.dumps(result, indent=2) + "\n")
