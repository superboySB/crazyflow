"""Time entire PPO updates at multiple environment counts on one GPU."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as j
import numpy as np

from . import env, maps, net, plant, train


def measure(bank, tables, n, repeats):
    args = SimpleNamespace(
        envs=n,
        horizon=32,
        chunks=1,
        mode="route",
        objective="standard",
        epochs=4,
        minibatches=8,
        lr=0.00045,
        iterations=1200,
    )
    optimizer, _, update, _ = train.build(args, tables)
    keys = jax.random.split(jax.random.key(2027), 4)
    f = env.spawn(bank, plant.setup(tables), keys[0], n)
    params = net.init(keys[1], 58, 4), net.init(keys[2], 58, 1)
    state = optimizer.init(params)
    jax.block_until_ready((params, state, f))
    times = []
    for i in range(repeats + 3):
        key = jax.random.fold_in(keys[3], i + 1)
        frac = j.asarray((i + 1) / 1200)
        jax.block_until_ready((key, frac))
        start = time.perf_counter()
        f, params, state, stats = update(bank, f, params, state, key, frac)
        jax.block_until_ready((f, params, state, stats))
        times.append(time.perf_counter() - start)
    elapsed = times[3:]
    return dict(
        worlds=n,
        batch=n * 32,
        warmup=times[:3],
        seconds=elapsed,
        median_s=float(np.median(elapsed)),
        decisions_s=float(32 * n / np.median(elapsed)),
        hz500_steps_s=float(32 * n * plant.TICKS / np.median(elapsed)),
    )


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--out", type=Path, default=Path("outputs/scale.json"))
    p.add_argument(
        "--worlds", type=int, nargs="+", default=[128, 512, 2048, 4096, 8192, 16384, 32768]
    )
    p.add_argument("--repeats", type=int, default=20)
    args = p.parse_args(argv)
    if any(n < 8 or n % 8 for n in args.worlds) or args.repeats < 1:
        p.error("Expected positive repeats and environment counts divisible by eight")
    bank = env.load(args.maps)
    tables = plant.tables()
    data = dict(device=jax.devices()[0].device_kind, jax=jax.__version__, results=[])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    for n in args.worlds:
        result = measure(bank, tables, n, args.repeats)
        data["results"].append(result)
        print(n, round(result["median_s"], 5), round(result["decisions_s"]), flush=True)
        train.write(args.out, data)
