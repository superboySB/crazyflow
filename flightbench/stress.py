"""Wind sweep using paired launch offsets, mass, phase and direction at every level."""

import argparse
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import env, evaluate, maps, net, plant, train

KEY = int(maps.SHA256[8:16], 16)
LEVELS = (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
FIELDS = ("success", "hit", "bounds", "passed", "progress_speed", "seconds")


def launch(bank, model, count):
    noise = np.random.default_rng(KEY).uniform(-1.0, 1.0, (8 * count, 14)).astype(np.float32)
    return env.reset(bank, model, j.arange(8 * count) % 8, j.asarray(noise), "storm")


def run(checker, bank, sim, f, weights, batch):
    rates = {name: [] for name in FIELDS}
    for level in LEVELS:
        varied = f._replace(wind=level * f.wind, gust=level * f.gust)
        rows = []
        for k in range(0, len(f.scene), batch):
            ix = slice(k, k + batch)
            group = jax.tree.map(lambda x: x[ix], varied)
            pos, trace = jax.device_get(sim(bank, group, weights))
            origin = np.asarray(group.body.pos)
            rows.extend(
                checker.score(p, t, (k + i) % 8, o)
                for i, (p, t, o) in enumerate(zip(pos, trace, origin, strict=True))
            )
        for field, values in rates.items():
            values.append(np.array([r[field] for r in rows]).reshape(-1, 8))
    return {name: np.stack(values) for name, values in rates.items()}


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--out", type=Path, default=Path("outputs/stress"))
    p.add_argument(
        "--policies",
        nargs="+",
        default=["bend", "route", "robust", "vision", "imu", "vision_rl", "imu_rl"],
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    p.add_argument("--repeats", type=int, default=32)
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args(argv)
    if min(args.repeats, args.batch) < 1:
        p.error("Expected positive sample counts")
    args.out.mkdir(parents=True, exist_ok=False)
    bank = env.load(args.maps)
    checker = evaluate.Checker(args.maps)
    base = plant.tables()
    model = plant.setup(base)
    f = launch(bank, model, args.repeats)
    sims = {}
    data = dict(
        test_key=KEY,
        levels=LEVELS,
        repeats=args.repeats,
        seeds=args.seeds,
        cases=maps.NAMES,
        results={},
    )
    outcomes = {}
    for name in args.policies:
        baseline = name.startswith("fixed") or name == "bend"
        for seed in [None] if baseline else args.seeds:
            tag = name if baseline else f"{name}_{seed}"
            if baseline:
                weights, mode = (), name
            else:
                weights, mode, tables, _ = net.load(args.root / name / str(seed) / "best.npz")
                if tables != base:
                    p.error("Wind sweep uses nominal calibration")
            if mode not in sims:
                sims[mode] = evaluate.simulator(model, mode)
            rows = run(checker, bank, sims[mode], f, weights, args.batch)
            outcomes.update({f"{tag}__{k}": v for k, v in rows.items()})
            rates = {k: v.mean(axis=(1, 2)).tolist() for k, v in rows.items()}
            data["results"][tag] = rates
            print(tag, np.round(rates["success"], 4), flush=True)
            train.write(args.out / "stress.json", data)
    np.savez_compressed(args.out / "stress.npz", **outcomes)
