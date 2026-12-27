"""Paired independent, full-duration Crazyflow games and cross-play."""

import time
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import imagine, plant, ppo, rally, rules, skill, train
from .storage import digest, read, write

EVAL_KEY = 812609
CROSS_KEY = 675914
PROBE_KEY = 807408
SEEDS = (11, 22, 33, 44, 55)
METHODS = {
    "attack": ("large", "small", "ma", "limited", "cut"),
    "juggle": ("large", "small"),
    "duel": ("large", "small"),
}
LEVELS = {**rally.LEVELS, "storm": (0.10, 0.20, 0.90, 0.07)}


def folder(source, task, method, seed):
    return source / method / task / str(seed)


def verified(path):
    cfg = read(path / "config.json")
    if cfg["sha256"] != digest(path / "best.npz"):
        raise ValueError(f"Unexpected weights in {path}")
    history = read(path / "history.json")
    best = max(history, key=lambda v: v["score"])
    if best != read(path / "selection.json") or history[-1]["step"] != cfg["steps"]:
        raise ValueError(f"Validation mismatch in {path}")
    return cfg, best


def check(source, task, seeds, methods):
    """Verify all selections and training budgets before reading the independent test set."""
    skill, _ = verified(source / "skill")
    results = {}
    for seed in seeds:
        records = {}
        for name in methods:
            path = folder(source, task, name, seed)
            cfg, best = verified(path)
            if cfg["low"] != skill["sha256"] or cfg["task"] != task or cfg["seed"] != seed:
                raise ValueError(f"Incorrect skill, seed or task for {name}")
            if cfg["validation_key"] != train.VALID or cfg["validation_key"] in (
                EVAL_KEY,
                CROSS_KEY,
            ):
                raise ValueError("Expected disjoint validation data")
            if name in ("ma", "cut") and (
                cfg["world"] != digest(path / "world.npz") or cfg["detach"] != (name == "cut")
            ):
                raise ValueError("World model differs from training")
            records[name] = dict(
                sha256=cfg["sha256"],
                batch=cfg["batch"],
                steps=cfg["steps"],
                seconds=cfg["seconds"],
                validation=best,
                frames=cfg["frames"],
                validation_count=len(read(path / "history.json")),
                simulated=cfg["env_frames"] // cfg["frames"],
                imagined=cfg.get("imagined", 0),
                body_steps=cfg["drone_steps"],
                validation_batch=cfg["validate"],
            )
        for key in ("frames", "validation_count", "validation_batch"):
            if len({d[key] for d in records.values()}) != 1:
                raise ValueError("Unmatched training cutoff or validation schedule")
        totals = {
            d["simulated"] + d["imagined"] for name, d in records.items() if name != "limited"
        }
        if len(totals) > 1:
            raise ValueError("Expected equal total training episodes")
        if (
            "limited" in methods
            and "ma" in methods
            and records["limited"]["simulated"] != records["ma"]["simulated"]
        ):
            raise ValueError("Simulator cap mismatch")
        results[str(seed)] = records
    return results


def per_episode(task, state, world, trace):
    metrics = rally.metrics(task, state, world)
    data = dict(**metrics, code=state.code)
    if task == "duel":
        data.update(served=(world.learner == 0), script=world.opponent)
    if task == "attack":
        ball = trace[1][state.duration - 1, j.arange(len(state.duration))]
        data.update(
            x=ball[:, 0], y=ball[:, 1], spike=state.spike, strict=state.target & state.downward
        )
    if task == "juggle":
        b, events = trace[1], trace[3]
        before_end = j.arange(len(events))[:, None] < state.duration
        mids = (events[..., 1] != 0) & before_end
        first = j.argmax(mids, 0)
        first_height = b[first, j.arange(len(first)), 2]
        data.update(
            first_height=j.where(state.crosses > 0, first_height, 0.0),
            strict=state.alive & (state.crosses >= 10) & (state.highs == state.crosses),
        )
    return data


def simulator(task, p, n):
    @jax.jit
    def matches(low, actor, opponent, key, level, mode):
        state, w, _, trace = rally.play(
            task,
            p,
            low,
            actor,
            opponent,
            key,
            n,
            level,
            0.0,
            mode,
            rules.HORIZON[task],
            record=task != "duel",
            train=False,
        )
        return per_episode(task, state, w, trace)

    return matches


def init_actor(seed):
    a, _ = jax.random.split(jax.random.key(seed))
    return ppo.init(a, rally.OBS, 4, gain=0.02)


def describe(task, values):
    row = {
        k: float(np.mean(v, dtype=np.float64))
        for k, v in values.items()
        if k not in ("code", "served", "script", "x", "y")
    }
    if task == "duel":
        serve = values["served"]
        row.update(
            serve_win=float(values["win"][serve].mean()),
            receive_win=float(values["win"][~serve].mean()),
        )
    return row


def evaluate_task(args, task, p, low):
    methods = METHODS[task] if not args.methods else args.methods
    if not args.methods and "cut" in methods and not (args.source / "cut").exists():
        methods = tuple(m for m in methods if m != "cut")
    selection = check(args.source, task, args.seed, methods)
    play = simulator(task, p, args.episodes)
    path = args.output
    data = []
    rows = []
    models = {}
    cut_models = {}

    @jax.jit
    def model_check(actor, net):
        real = imagine.collect(p, low, actor, jax.random.key(PROBE_KEY), args.episodes, 400, 0.0)
        return imagine.compare(net, actor, real)

    def test(seed, name, condition, params, base):
        case = LEVELS[condition]
        result = jax.device_get(play(base, params, params, jax.random.key(EVAL_KEY), case, 4))
        data.append(result)
        rows.append(dict(seed=seed, method=name, condition=condition, **describe(task, result)))

    agents = {}
    for s in args.seed:
        for name in methods:
            folder_path = folder(args.source, task, name, s)
            params = ppo.load(folder_path / "best.npz")
            for condition in LEVELS:
                test(s, name, condition, params, low)
            if task == "duel":
                agents[f"{name}-{s}"] = params
            if name in ("ma", "cut"):
                stats = model_check(params, ppo.load(folder_path / "world.npz"))
                target = cut_models if name == "cut" else models
                target[str(s)] = {k: float(v) for k, v in stats.items()}
            if name == "large":
                test(s, "initial", "nominal", init_actor(s), low)
                test(s, "guide", "nominal", params, jax.tree.map(j.zeros_like, low))
                if (args.source / "court" / "best.npz").is_file():
                    verified(args.source / "court")
                    test(
                        s,
                        "transfer",
                        "nominal",
                        params,
                        ppo.load(args.source / "court" / "best.npz"),
                    )
            print(task, s, name, "complete", flush=True)
    report = dict(
        device=jax.devices()[0].device_kind,
        task=task,
        key=EVAL_KEY,
        n=args.episodes,
        selection=selection,
        rows=rows,
        models=models,
        cut_models=cut_models,
    )
    write(path / f"{task}.json", report)
    np.savez_compressed(
        path / f"{task}.npz", **{k: np.stack([d[k] for d in data]) for k in data[0]}
    )
    if task == "duel" and len(agents) > 1:
        pairs = []
        outcomes = []
        for a, b in combinations(agents, 2):
            result = jax.device_get(
                play(low, agents[a], agents[b], jax.random.key(CROSS_KEY), LEVELS["nominal"], 2)
            )
            pairs.append(dict(a=a, b=b, **describe(task, result)))
            outcomes.append(result["net"])
        write(
            path / "cross.json",
            dict(key=CROSS_KEY, agents=list(agents), n=args.episodes, pairs=pairs),
        )
        np.savez_compressed(path / "cross.npz", outcomes=np.stack(outcomes))


def diagnose_skills(args, p):
    rows = []
    for profile in ("generic", "court"):
        probe = jax.jit(
            lambda m: skill.rollout(
                p, m, jax.random.key(PROBE_KEY), args.episodes * 4, 0.0, profile == "court"
            )[1]
        )
        for skill_name in ("skill", "court"):
            path = args.source / skill_name
            if not path.exists():
                continue
            cfg, _ = verified(path)
            metrics = probe(ppo.load(path / "best.npz"))
            rows.append(
                dict(
                    model=skill_name,
                    profile=profile,
                    episodes=args.episodes * 4,
                    weight=cfg["sha256"],
                    **{k: float(v) for k, v in metrics.items()},
                )
            )
    write(args.output / "skill.json", dict(key=PROBE_KEY, rows=rows))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("release"))
    parser.add_argument("--output", type=Path, default=Path("outputs/test"))
    parser.add_argument("--seed", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--episodes", type=int, default=2048)
    parser.add_argument("--task", nargs="+", choices=list(METHODS), default=list(METHODS))
    parser.add_argument("--methods", nargs="+", choices=["large", "small", "ma", "limited", "cut"])
    args = parser.parse_args()
    if args.episodes < 4 or args.episodes % 4:
        parser.error("choose a positive multiple of four for balanced opponents and serving sides")
    args.output.mkdir(exist_ok=True, parents=True)
    d = args.source / "skill"
    p = plant.load_vehicle(d / "vehicle.toml", d / "controller.toml")
    low = ppo.load(d / "best.npz")
    begin = time.perf_counter()
    diagnose_skills(args, p)
    for task in args.task:
        evaluate_task(args, task, p, low)
    print("Evaluation seconds", round(time.perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    main()
