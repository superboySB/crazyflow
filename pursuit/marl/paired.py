"""Preselect on validation histories and pair every controller on fresh held-out scenes."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np

from pursuit import flight, learning

from . import common as c
from . import real, report, world
from .extended import BUDGETS, METHODS, SUITES, TEST_KEY, N, scenes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def costs(cfg, method, step, world_count):
    """Count fresh collections and window recomputation separately."""
    decisions = step * cfg["batch"] * c.H
    windows = max(0, step - cfg["online"]["warmup"]) * cfg["batch"] * cfg["online"]["horizon"]
    physical = decisions if method != "mabptt" else world_count
    imagined = decisions if method == "mabptt" else windows if method == "supermimic" else 0
    replay = windows if method == "direct" else 0
    return dict(
        collected=physical, imagined=imagined, replayed=replay, total=physical + imagined + replay
    )


def checkpoint(folder, step, selected):
    if step == selected:
        return folder / "best.npz"
    return folder / "snapshots" / f"{step}.npz"


def selections(args, cfg):
    """Freeze all choices before touching a held-out scene."""
    world_steps = json.loads((args.world / "timing.json").read_text())["team_steps"]
    limit = cfg["updates"] * cfg["batch"] * c.H
    result = {}
    for seed in cfg["seeds"]:
        logs = {m: report.validation(args.root / m / str(seed) / "validation.csv") for m in METHODS}
        deadline = min(x[-1]["total_s"] for x in logs.values())
        cut = {"seconds": deadline}
        for method, rows in logs.items():
            folder = args.root / method / str(seed)
            conf = json.loads((folder / "config.json").read_text())
            if (
                conf["seed"] != seed
                or conf["algorithm"] != method
                or any(conf[k] != v for k, v in cfg.items())
            ):
                raise ValueError(f"Mismatched configuration {folder}")
            if rows[-1]["team_steps"] != limit:
                raise ValueError(f"Unfinished training in {folder}")
            best = max(rows, key=lambda x: x["val/score"])
            entries = {}
            for name, eligible in (
                ("full", rows),
                (
                    "all_steps",
                    [
                        r
                        for r in rows
                        if costs(cfg, method, int(r["step"]), world_steps)["total"] <= limit
                    ],
                ),
                ("clock", [r for r in rows if r["total_s"] <= deadline]),
                ("half", [r for r in rows if r["team_steps"] <= limit // 2]),
            ):
                if not eligible:
                    raise ValueError(f"No validation under {name} for {folder}")
                choice = max(eligible, key=lambda x: x["val/score"])
                step = int(choice["step"])
                path = checkpoint(folder, step, int(best["step"]))
                with np.load(path, allow_pickle=False) as pack:
                    if (
                        int(pack["step"]) != step
                        or int(pack["seed"]) != seed
                        or float(pack["result"]) != choice["val/score"]
                    ):
                        raise ValueError(f"Selection mismatch for {path}")
                end = eligible[-1]
                entries[name] = dict(
                    step=step,
                    available=int(end["step"]),
                    score=choice["val/score"],
                    val_safe=choice["val/safe"],
                    sha256=digest(path),
                    charged=costs(cfg, method, int(end["step"]), world_steps),
                    elapsed_s=end["total_s"],
                )
            cut[method] = entries
        result[str(seed)] = cut
    return result


def evaluate(args, cfg):
    choice = selections(args, cfg)
    low, meta = learning.read(world.LOW)
    cases = {s: scenes(s) for s in SUITES}
    clear = {}
    for name, scene in cases.items():
        delta = np.asarray(scene.agents)[:, :, None, :2] - np.asarray(scene.cylinders)[:, None]
        clear[name] = np.linalg.norm(delta, axis=-1).min((1, 2)) >= 0.17

    @jax.jit
    def run(net, scene):
        eps = jnp.zeros((c.H, N, 3, 3))
        reward, ticks = real.episode(low, meta["tables"], net, scene, eps, "test")
        return dict(smooth=reward, **flight.summary(ticks))

    def scores(net):
        cases_data = [jax.device_get(run(net, s)) for s in cases.values()]
        merged = jax.tree.map(lambda *x: np.concatenate(x), *cases_data[:3])
        return (
            {
                "primary": report.aggregate(merged),
                "initially_clear": {
                    s: report.aggregate(jax.tree.map(lambda x: x[clear[s]], r))
                    for s, r in zip(SUITES, cases_data)
                    if not clear[s].all()
                },
                **{s: report.aggregate(r) for s, r in zip(SUITES, cases_data)},
            },
            jax.tree.map(lambda *x: np.stack(x), *cases_data),
        )

    rows = []
    episode = []
    initial = {}
    for seed in cfg["seeds"]:
        initial[str(seed)] = scores(c.actor_init(seed))[0]
        for method in METHODS:
            folder = args.root / method / str(seed)
            selected = choice[str(seed)][method]
            full = selected["full"]["step"]
            for step in sorted({r["step"] for r in selected.values()}):
                net = c.read(checkpoint(folder, step, full))
                metrics, arrays = scores(net)
                tags = [k for k in BUDGETS if selected[k]["step"] == step]
                rows.append(dict(seed=seed, method=method, step=step, budgets=tags, **metrics))
                episode.append(
                    {
                        k: arrays[k]
                        for k in ("success", "safe", "first", "reward", "smooth", "collision")
                    }
                )
                print(
                    seed,
                    method,
                    step,
                    tags,
                    metrics["primary"]["safe"],
                    metrics["mixed"]["safe"],
                    flush=True,
                )
    arrays = jax.tree.map(lambda *x: np.stack(x), *episode)
    np.savez_compressed(args.output / "episodes.npz", **arrays)
    results = dict(
        seed=TEST_KEY,
        count=N,
        suites=SUITES,
        primary=SUITES[:3],
        initial_pillar_conflicts={name: np.flatnonzero(~v).tolist() for name, v in clear.items()},
        backend=jax.default_backend(),
        tracking_sha256=digest(world.LOW),
        frozen_sha256=digest(args.world / "best.npz"),
        selections=choice,
        initial=initial,
        rows=rows,
    )
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    summary = statistics(results)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def by_seed(results, budget, method, suite, field):
    def get(row):
        m = row[suite]
        return m[field] * 100 / m["episodes"] if field in ("safe", "success") else m[field]

    return np.array(
        [get(r) for r in results["rows"] if budget in r["budgets"] and r["method"] == method]
    )


def statistics(results):
    def describe(x):
        return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else None)

    out = {}
    for budget in BUDGETS:
        out[budget] = {}
        for case in ("primary", *SUITES):
            row = {}
            for key in ("safe", "success", "reward", "first_s", "smooth"):
                pairs = {m: by_seed(results, budget, m, case, key) for m in METHODS}
                records = {m: describe(x) for m, x in pairs.items()}
                for a, b in (
                    ("direct", "mappo"),
                    ("supermimic", "mappo"),
                    ("mabptt", "mappo"),
                    ("supermimic", "direct"),
                    ("mabptt", "supermimic"),
                ):
                    d = pairs[a] - pairs[b]
                    records[f"{a}_minus_{b}"] = dict(**describe(d), positive=int((d > 0).sum()))
                row[key] = records
            out[budget][case] = row
    return out
