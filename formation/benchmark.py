"""End-to-end PPO throughput, including the 900 x 10 physics steps per update."""

import json
import time

import jax
import numpy as np

from . import rl, task


def measure(args, cfg, tables):
    """Time full synchronized PPO updates after a discarded warm-up update."""
    args.output.mkdir(parents=True, exist_ok=True)
    log = {
        "device": jax.devices()[0].device_kind,
        "config": cfg,
        "repeats": args.repeats,
        "rows": [],
    }
    for n in args.batches:
        params = dict(cfg, batch=n)
        init, fn, _ = rl.create(params, tables)
        p = init(43)
        key = jax.random.key(33)
        start = time.perf_counter()
        compiled = fn.lower(p, key, 10, 2, 0.7).compile()
        compile_s = time.perf_counter() - start
        temp = compiled.memory_analysis().temp_size_in_bytes
        times = []
        for i in range(args.repeats + 1):
            t = time.perf_counter()
            p, s = fn(p, jax.random.fold_in(key, i), 10, 2, 0.7)
            jax.block_until_ready((p, s))
            elapsed = time.perf_counter() - t
            if i > 0:
                times.append(elapsed)
        med = float(np.median(times))
        row = {
            "batch": n,
            "seconds": times,
            "median": med,
            "task_frames_per_sec": n * task.STEPS / med,
            "agent_decisions_per_sec": n * task.H * len(task.SHAPES[cfg["shape"]]) / med,
            "compile_s": compile_s,
            "temporary_bytes": temp,
            "last_entropy": float(s["entropy"]),
        }
        print(row, flush=True)
        log["rows"].append(row)
        (args.output / "throughput.json").write_text(json.dumps(log, indent=2) + "\n")
        del p, fn, compiled
        jax.clear_caches()
