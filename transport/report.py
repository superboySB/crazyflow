"""Paired statistics from released episode arrays and validation ledgers."""

import csv
import json

import numpy as np

from . import runtime as rt

SEEDS = (31, 73, 211)
GROUPS = ("official", "primary", "wide")
MAIN = ("train", "demo", "three", "four", "five", "six", "stiff", "dense")
EXTRA = ("train", "stiff", "six", "dense")


def seeds(group):
    return (0,) if group == "official" else SEEDS


def read(path):
    return json.loads(path.read_text())


def ledger(path):
    with path.open() as stream:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def inspect(directory):
    """Find the validation checkpoint and charge every scheduled update."""
    config = read(directory / "config.json")
    history = ledger(directory / "validation.csv")
    perf = read(directory / "timing.json")
    best = max(history, key=lambda r: r["score"])
    cfg = config["config"]
    with np.load(directory / "best.npz", allow_pickle=False) as w:
        if best["step"] != w["step"] or best["score"] != w["score"]:
            raise ValueError(f"Selected policy mismatch in {directory}")
    workload = cfg["worlds"] * config["horizon"] * 2
    timed = np.array(perf["seconds_per_update"])[1:]
    return dict(
        seed=config["seed"],
        worlds=cfg["worlds"],
        step=int(best["step"]),
        best_score=best["score"],
        best_delivered=best["delivered"],
        last_score=history[-1]["score"],
        last_delivered=history[-1]["delivered"],
        update_median_s=float(np.median(timed)),
        frames_per_s=float(workload / np.median(timed)),
        **{k: v for k, v in perf.items() if k != "seconds_per_update"},
    )


def costs(root):
    same = []
    costs = {}
    for group in GROUPS[1:]:
        costs[group] = [inspect(root / group / str(seed)) for seed in SEEDS]
    for seed in SEEDS:
        records = {
            g: ledger(root / g / str(seed) / "validation.csv") for g in GROUPS[1:]
        }
        cutoff = min(history[-1]["wall_seconds"] for history in records.values())
        row = dict(seed=seed, limit_s=cutoff)
        for g, history in records.items():
            best = max(
                (p for p in history if p["wall_seconds"] <= cutoff),
                key=lambda p: p["score"],
            )
            row[g] = {
                k: best[k]
                for k in ("step", "wall_seconds", "score", "delivered", "settled")
            }
        same.append(row)
    return dict(training=costs, common_validation_wall=same)


def describe(values):
    return dict(
        mean=float(np.mean(values)),
        sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
        values=list(map(float, values)),
    )


def distributions(folder, scene, group):
    arrays = []
    for seed in seeds(group):
        with np.load(
            folder / f"{scene}-{group}-{seed}.npz", allow_pickle=False
        ) as data:
            arrays.append(dict(data))
    combined = {key: np.stack([item[key] for item in arrays]) for key in arrays[0]}
    stats = {
        key: describe(value.mean(axis=1, dtype=np.float64))
        for key, value in combined.items()
    }
    return stats, combined


def paired(after, before, indices):
    """Resample world IDs jointly across methods and seeds, conditional on these policies."""
    diff = after.astype(float) - before.astype(float)
    by_world = diff.mean(axis=0)
    boot = by_world[indices].mean(axis=1)
    return dict(
        gained=(diff > 0).sum(axis=1).tolist(),
        lost=(diff < 0).sum(axis=1).tolist(),
        change=describe(diff.mean(axis=1)),
        conditional_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def results(root):
    data = root / "report"
    changes = {}
    main = {}
    feedback = {}
    indices = np.random.default_rng(1841).integers(
        1000, size=(2000, 1000), dtype=np.int32
    )
    for scene in MAIN:
        main[scene] = {}
        changes[scene] = {}
        hit = {}
        for name in GROUPS:
            stats, ep = distributions(data, scene, name)
            if len(ep["delivered"][0]) != 1000:
                raise ValueError("Expected 1000 paired worlds")
            main[scene][name] = stats
            hit[name] = ep["delivered"]
        for a, b in (
            ("primary", "official"),
            ("wide", "official"),
            ("wide", "primary"),
        ):
            changes[scene][a + "_minus_" + b] = paired(hit[a], hit[b], indices)
    for scene in EXTRA:
        feedback[scene] = {}
        for name in GROUPS:
            raw, left = distributions(data / "raw", scene, name)
            protected, right = distributions(data / "guard", scene, name)
            for k in ("stiffness", "agents", "n_obstacles"):
                if not np.array_equal(left[k], right[k]):
                    raise ValueError("Unpaired conditions")
            feedback[scene][name] = dict(
                raw=raw,
                guard=protected,
                delta=paired(right["delivered"], left["delivered"], indices),
            )
    extra = None
    if (data / "lower" / "results.csv").is_file():
        extra = dict(run=inspect(root / "lower" / "31"), scenes={})
        for scenario in MAIN:
            with (
                np.load(
                    data / "lower" / f"{scenario}-lower-31.npz", allow_pickle=False
                ) as arr,
                np.load(data / f"{scenario}-primary-31.npz", allow_pickle=False) as ref,
            ):
                extra["scenes"][scenario] = dict(
                    delivery=paired(
                        arr["delivered"][None], ref["delivered"][None], indices
                    ),
                    results=rt.summarize(dict(arr)),
                )
    return dict(
        lower=extra,
        test_seed=rt.TEST,
        held_out=main,
        paired_delivery=changes,
        feedback=feedback,
        **costs(root),
    )
