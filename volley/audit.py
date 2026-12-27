"""Repeat representative GPU test groups on CPU and compare per-episode outcomes."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import numpy as np

from . import evaluate, plant, ppo
from .storage import read, write


def inspect(source, task, p, low, seed):
    report = read(source / "test" / f"{task}.json")
    if report["key"] != evaluate.EVAL_KEY:
        raise ValueError("Unexpected test seed")
    n = report["n"]
    play = evaluate.simulator(task, p, n)
    methods = ["large", "ma", "cut"] if task == "attack" else ["large"]
    records = evaluate.check(source, task, [seed], methods)
    rows = []
    with np.load(source / "test" / f"{task}.npz") as bundle:
        saved = {
            k: bundle[k]
            for k in (
                "reward",
                "code",
                "hits",
                "target" if task == "attack" else "net" if task == "duel" else "high",
            )
        }
    for i, row in enumerate(report["rows"]):
        method = row["method"]
        name = row["condition"]
        if row["seed"] != seed or method not in methods or name not in ("nominal", "gust"):
            continue
        if report["selection"][str(seed)][method] != records[str(seed)][method]:
            raise ValueError("Tested policy differs from published policy")
        actor = ppo.load(evaluate.folder(source, task, method, seed) / "best.npz")
        now = jax.device_get(
            play(low, actor, actor, jax.random.key(evaluate.EVAL_KEY), evaluate.LEVELS[name], 4)
        )
        diffs = {k: int(np.sum(saved[k][i] != now[k])) for k in saved if k != "reward"}
        delta = now["reward"] - saved["reward"][i]
        entry = dict(
            seed=seed,
            task=task,
            method=method,
            condition=name,
            episodes=n,
            mean_reward_delta=float(delta.mean()),
            reward_mae=float(np.abs(delta).mean()),
            different=diffs,
        )
        rows.append(entry)
        print(entry, flush=True)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/audit"))
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        parser.error("run with CF_DEVICE=cpu")
    d = args.source / "skill"
    p = plant.load_vehicle(d / "vehicle.toml", d / "controller.toml")
    low = ppo.load(d / "best.npz")
    rows = []
    for task in evaluate.METHODS:
        rows.extend(inspect(args.source, task, p, low, args.seed))
    args.output.mkdir(exist_ok=True, parents=True)
    write(
        args.output / "audit.json",
        dict(platform=jax.default_backend(), key=evaluate.EVAL_KEY, rows=rows),
    )


if __name__ == "__main__":
    main()
