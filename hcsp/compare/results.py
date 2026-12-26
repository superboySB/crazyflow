"""Independent paired Crazyflow matches after validation checkpoint selection."""

import json
import shutil

import jax
import jax.numpy as j
import numpy as np

from .. import game, league, plant, train
from . import agents, arena, world
from .runner import LOW, episode_metrics, write

METHODS = ("ma", "mappo", "wm")
TEST_KEY = 92177
CASES = {
    "duel": (game.CASES["duel"], 1.0, False),
    "gust": ((0.065, 0.14, 0.60, 1.04, 0.05), 1.0, False),
    "shift": ((0.065, 0.14, 0.60, 1.04, 0.05), 1.1, True),
}


def load(path):
    return json.loads(path.read_text())


def timed(history, seconds):
    eligible = [v for v in history if v["seconds"] <= seconds]
    if not eligible:
        raise ValueError("No completed validation by the common deadline")
    return max(eligible, key=lambda v: v["reward"])


def freeze(source, seed):
    """Choose before play; on a release verify and reuse the time-matched checkpoint."""
    folders = {name: source / name / str(seed) for name in METHODS}
    configs = {m: load(path / "config.json") for m, path in folders.items()}
    logs = {m: load(path / "history.json") for m, path in folders.items()}
    for field in (
        "seed",
        "low_hash",
        "steps",
        "batch",
        "validate",
        "validation_key",
        "interval",
        "epochs",
        "ppo_lr",
        "collect",
        "fit_steps",
    ):
        if len({cfg[field] for cfg in configs.values()}) != 1:
            raise ValueError("Unmatched " + field)
    if configs["wm"]["world_hash"] != league.fingerprint(folders["ma"] / "world.npz"):
        raise ValueError("MAPPO-WM used a different world")
    deadline = min(logs[m][-1]["seconds"] for m in ("ma", "mappo"))
    choice = {}
    for m, path in folders.items():
        cfg = configs[m]
        if cfg["simulated"] + cfg["imagined"] != cfg["batch"] * cfg["steps"]:
            raise ValueError("Budget mismatch")
        if (
            league.fingerprint(path / "actor.npz") != cfg["actor_hash"]
            or league.fingerprint(LOW) != cfg["low_hash"]
        ):
            raise ValueError("Actor or low-level checkpoint mismatch")
        best = max(logs[m], key=lambda row: row["reward"])
        match = timed(logs[m], deadline)
        if best != load(path / "selection.json"):
            raise ValueError("Selection does not match validation")
        copy = path / "timed.npz"
        if (path / "snapshots").is_dir():
            shutil.copyfile(path / "snapshots" / f"{match['step']}.npz", copy)
            write(path / "timed.json", dict(match, hash=league.fingerprint(copy)))
        held = load(path / "timed.json")
        if held.pop("hash") != league.fingerprint(copy) or held != match:
            raise ValueError("Time-matched actor mismatch")
        choice[m] = dict(
            best=best["step"],
            timed=match["step"],
            seconds=cfg["seconds"],
            timed_seconds=match["seconds"],
            deadline=deadline,
        )
    return choice


def credit(p, model, actor, start, ctx):
    """Sensitivity of a later teammate's score to the first player's aim logits."""
    noise = j.zeros((3, len(start.ball), 2))

    def downstream(eps, detach):
        predicted = world.imagine(p, model, actor, start, ctx, eps, detach=detach)
        return predicted[1:].sum() / 4.5

    result = {}
    for name, detach in (("linked", False), ("cut", True)):
        grad = jax.grad(downstream)(noise, detach)[0]
        result[name] = j.linalg.norm(grad, axis=-1).mean()
    return result


def evaluator(p, low, key, eps):
    @jax.jit
    def evaluate(actor, noise, spread, interpolate):
        seg, frames = arena.simulate(
            p, low, actor, key, eps, noise=noise, spread=spread, full=True, interpolate=interpolate
        )
        metrics = episode_metrics(seg, frames)
        first, second, attack = arena.score(seg)
        metrics.update(pass_quality=first, set_quality=second, attack_quality=attack / 2.5)
        end, _ = league.terminal(frames[-1])
        return metrics, tuple(a[:, 0] for a in frames), end[0], seg

    return evaluate


def episode_log(path, records):
    """Keep the exact paired outcomes. Axis 0 follows rows in the matching JSON."""
    fields = {
        name: np.stack([record[name] for record in records])
        for name in ("reward", "net", "seconds_played", "complete")
    }
    np.savez_compressed(path, **fields)


def limited(args):
    """Secondary arm. Hold the number of real acquisitions and validations fixed."""
    source = args.source or args.output
    args.output.mkdir(parents=True, exist_ok=True)
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    fn = evaluator(p, train.load(LOW), jax.random.key(TEST_KEY), j.zeros((3, args.episodes, 2)))
    rows = []
    records = []
    for seed in args.seed:
        path = source / "limited" / str(seed)
        ref = source / "ma" / str(seed)
        cfg = load(path / "config.json")
        if cfg["simulated"] != load(ref / "config.json")["simulated"]:
            raise ValueError("Unmatched real acquisition")
        if (
            league.fingerprint(LOW) != cfg["low_hash"]
            or league.fingerprint(path / "actor.npz") != cfg["actor_hash"]
        ):
            raise ValueError("Actor or low-level checkpoint mismatch")
        history = load(path / "history.json")
        if len(history) != len(load(ref / "history.json")):
            raise ValueError("Unmatched validation count")
        best = max(history, key=lambda row: row["reward"])
        if best != load(path / "selection.json"):
            raise ValueError("Selection does not match validation")
        actor = train.load(path / "actor.npz")
        for case, spec in CASES.items():
            metrics, *_ = fn(actor, *spec)
            records.append(jax.device_get(metrics))
            row = dict(
                seed=seed,
                case=case,
                step=best["step"],
                seconds=cfg["seconds"],
                **{k: float(v.mean()) for k, v in metrics.items()},
            )
            rows.append(row)
            print(row, flush=True)
    episode_log(args.output / "limited-scores.npz", records)
    write(args.output / "limited.json", dict(key=TEST_KEY, n=args.episodes, rows=rows))


def run(args):
    source = args.source or args.output
    args.output.mkdir(parents=True, exist_ok=True)
    # No trajectory enters the algorithm or changes the choice of weights.
    selected = {seed: freeze(source, seed) for seed in args.seed}
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    low = train.load(LOW)
    n = args.episodes
    key = jax.random.key(TEST_KEY)
    eps = j.zeros((3, n, 2))

    evaluate = evaluator(p, low, key, eps)

    @jax.jit
    def inspect(model, actor, seg, noise, spread, interpolate):
        first, second = jax.random.split(key)
        _, domain, rest = game.reset(p, first, n, noise, far_serves=True)
        anchors, _ = arena.station_set(second, n, spread, interpolate)
        ctx = arena.Context(anchors, domain, rest)
        initial = jax.tree.map(lambda x: x[0], seg.source)
        predicted = world.imagine(p, model, actor, initial, ctx, eps).sum(0) / 4.5
        gap = predicted - agents.team_return(seg)
        diagnostics = dict(mae=j.mean(j.abs(gap)), bias=j.mean(gap))
        return credit(p, model, actor, initial, ctx), diagnostics

    baseline = {}
    zero = jax.tree.map(j.zeros_like, train.load(source / "ma" / str(args.seed[0]) / "actor.npz"))
    for case, spec in CASES.items():
        metrics, *_ = evaluate(zero, *spec)
        baseline[case] = {k: float(v.mean()) for k, v in metrics.items()}
    rows = []
    records = []
    gradients = {}
    transfer = []
    for seed in args.seed:
        model = train.load(source / "ma" / str(seed) / "world.npz")
        for method in METHODS:
            path = source / method / str(seed)
            for budget, name in (("best", "actor"), ("timed", "timed")):
                actor = train.load(path / (name + ".npz"))
                for case, spec in CASES.items():
                    metrics, frames, end, seg = evaluate(actor, *spec)
                    v = {k: np.asarray(arr) for k, arr in metrics.items()}
                    records.append(v)
                    results = {k: float(a.mean()) for k, a in v.items()}
                    results.update(win_count=int(v["win"].sum()), loss_count=int(v["loss"].sum()))
                    rows.append(dict(seed=seed, method=method, budget=budget, case=case, **results))
                    print(
                        seed,
                        method,
                        budget,
                        case,
                        round(results["reward"], 5),
                        results["win_count"],
                        flush=True,
                    )
                    if budget == "best":
                        grad, gap = inspect(model, actor, seg, *spec)
                        transfer.append(
                            dict(
                                seed=seed,
                                case=case,
                                method=method,
                                **{k: float(val) for k, val in gap.items()},
                            )
                        )
                        if case == "duel" and method == "ma":
                            gradients[seed] = {k: float(val) for k, val in grad.items()}
                    if (
                        seed == args.seed[0]
                        and method != "wm"
                        and budget == "best"
                        and case != "gust"
                    ):
                        dest = args.output / "clips"
                        dest.mkdir(exist_ok=True)
                        np.savez(
                            dest / f"{case}-{method}.npz",
                            **{
                                k: np.asarray(a)[: int(end) + 1]
                                for k, a in zip(("x", "ball", "velocity", "events"), frames)
                            },
                        )
    episode_log(args.output / "scores.npz", records)
    write(
        args.output / "results.json",
        dict(
            key=TEST_KEY,
            n=n,
            device=jax.devices()[0].device_kind,
            selections=selected,
            gradient=gradients,
            transfer=transfer,
            fixed_aim=baseline,
            cases=CASES,
            clip=dict(seed=args.seed[0], episode=0),
            rows=rows,
        ),
    )


def common_clock(args):
    """Sensitivity to coarse checkpoint intervals: one wall budget across all seeds."""
    source = args.source or args.output
    args.output.mkdir(parents=True, exist_ok=True)
    # The slowest MA-BPTT seed defines a common clock. All MA best actors fit.
    # Use all published seeds even when retesting a single seed.
    full = load(source / "results.json")
    deadline = max(
        load(source / "ma" / seed / "history.json")[-1]["seconds"] for seed in full["selections"]
    )
    p = plant.load_vehicle("release/vehicle.toml", "release/controller.toml")
    fn = evaluator(p, train.load(LOW), jax.random.key(TEST_KEY), j.zeros((3, args.episodes, 2)))
    rows, records = [], []
    for seed in args.seed:
        path = source / "mappo" / str(seed)
        history = load(path / "history.json")
        best = timed(history, deadline)
        checkpoint = path / "clock.npz"
        if (path / "snapshots").is_dir():
            shutil.copyfile(path / "snapshots" / f"{best['step']}.npz", checkpoint)
            write(path / "clock.json", dict(best, hash=league.fingerprint(checkpoint)))
        held = load(path / "clock.json")
        if held.pop("hash") != league.fingerprint(checkpoint) or held != best:
            raise ValueError("Mismatched common-clock actor")
        actor = train.load(checkpoint)
        for case, spec in CASES.items():
            metrics, *_ = fn(actor, *spec)
            records.append(jax.device_get(metrics))
            row = dict(
                seed=seed,
                case=case,
                step=best["step"],
                seconds=best["seconds"],
                **{k: float(v.mean()) for k, v in metrics.items()},
            )
            rows.append(row)
            print(row, flush=True)
    episode_log(args.output / "clock-scores.npz", records)
    write(
        args.output / "clock.json",
        dict(key=TEST_KEY, n=args.episodes, deadline=deadline, rows=rows),
    )
