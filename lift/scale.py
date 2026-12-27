"""Measure synchronized policy plus official physics throughput, excluding compilation."""

import argparse
import time

import jax
import jax.numpy as j
import numpy as np

from . import policy, source
from .train import dump
from .world import World


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", nargs="+", type=int, default=[512, 2048, 8192, 16384, 32768])
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--model", default="release/residual/11/best.npz")
    p.add_argument("--out", default="outputs/scale.json")
    args = p.parse_args()
    path = source.resolve(args.out)
    path.parent.mkdir(exist_ok=True, parents=True)
    actor, step, mode, n = policy.load(source.resolve(args.model))
    w = World(n)

    @jax.jit
    def rollout(s, actor):
        def tick(s, _):
            u = policy.act(actor, w.observe(s), mode)
            s, r, done = w.advance(s, u)
            return s, (r, done)

        s, (r, d) = jax.lax.scan(tick, s, None, length=args.horizon)
        return s.qpos, r.mean(), (1.0 - j.any(d, 0).mean())

    results = dict(
        model=args.model,
        step=step,
        horizon=args.horizon,
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        samples=[],
    )
    for size in args.worlds:
        s = jax.jit(lambda k: w.batch(k, size))(jax.random.PRNGKey(3743))
        for _ in range(3):
            jax.block_until_ready(rollout(s, actor))
        seconds = []
        for _ in range(args.repeats):
            t = time.monotonic()
            _, r, alive = jax.block_until_ready(rollout(s, actor))
            seconds.append(time.monotonic() - t)
        rate = size * args.horizon / np.median(seconds)
        print(size, round(rate), float(r), float(alive))
        results["samples"].append(
            dict(worlds=size, seconds=seconds, rate=rate, reward=float(r), survival=float(alive))
        )
        dump(path, results)


if __name__ == "__main__":
    main()
