"""Preselect physical tests by budget and emit paired data, including every failure."""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from . import arena, evaluate, model, task, train
from . import network as nn

ROOT = Path("docs/super/release")
OUT = Path("outputs/super")
TEST = 6754321
SUITES = ("jitter", "wind", "stress")
SWEEP = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)
BASE = (*arena.METHODS, *arena.CONTROLS)


def at_budget(rows, seeds, model_s, allowed):
    eligible = [r for r in rows if allowed(r)]
    if not eligible:
        return None
    chosen = [evaluate.best(eligible, seed) for seed in seeds]
    return dict(
        last=eligible[-1]["step"],
        steps=[r["step"] for r in chosen],
        seconds=eligible[-1]["elapsed_s"] + model_s,
        checks=len(eligible) // len(seeds),
    )


def design(root):
    """Uses only validation history and training metadata, never any test score."""
    extra = [m for m in arena.EXTENDED if (root / m).is_dir()]
    phases = [m for m in arena.PHASED + arena.LONG_PHASED if (root / m).is_dir()]
    runs = [*BASE, *extra, *phases]
    configs = {m: evaluate.read(root / m / "config.json") for m in runs}
    base = configs["mappo"]
    seeds = base["seeds"]
    wm_costs = [evaluate.read(root / "models" / str(seed) / "metrics.json") for seed in seeds]
    model_steps = wm_costs[0]["agent_steps"]
    assert all(d["agent_steps"] == model_steps for d in wm_costs)
    history = {m: evaluate.read(root / m / "history.json") for m in runs}
    totals = {m: history[m][-1]["elapsed_s"] + configs[m]["model_s"] for m in runs}
    fastest = min(totals[m] for m in BASE)
    groups = dict(full={}, samples={}, wall={}, short={}, data={})
    for m in runs:
        spec = configs[m]
        family = m.removeprefix("long_")
        frozen = family in arena.FROZEN + arena.PHASED
        for k in ("batch", "seeds", "valid", "valid_key"):
            assert spec[k] == base[k], (m, k)
        if m in BASE or m in arena.PHASED:
            for k in ("steps", "checkpoints"):
                assert spec[k] == base[k], (m, k)
        assert history[m][-1]["step"] == spec["steps"]
        cost = spec["model_s"]
        assert abs(cost - (sum(d["total_s"] for d in wm_costs) if frozen else 0.0)) < 1e-5
        # Per seed, units are transitions of a single vehicle.
        agent_batch = task.N * spec["batch"]
        real = 0 if frozen else model.H * agent_batch
        imagined = (model.H if frozen else arena.WINDOW if m == "supermimic" else 0) * agent_batch
        overhead = model_steps if frozen else 0
        cap = base["steps"] * model.H * agent_batch
        limits = {
            "full": lambda r: True,
            "wall": lambda r: r["elapsed_s"] + cost <= totals["mappo"] + 1e-7,
            "short": lambda r: r["elapsed_s"] + cost <= fastest + 1e-7,
            "data": lambda r: overhead + r["step"] * real <= model_steps,
            "samples": lambda r: overhead + r["step"] * (real + imagined) <= cap,
        }
        for case, condition in limits.items():
            if m in phases and case != "full":
                continue
            if m in extra and case not in ("full", "wall"):
                continue
            entry = at_budget(history[m], seeds, cost, condition)
            if entry is None:
                continue
            entry.update(
                real=overhead + entry["last"] * real,
                imagined=entry["last"] * imagined,
                validation=entry["checks"] * spec["valid"] * task.N * model.H,
            )
            groups[case][m] = entry
    return dict(
        groups=groups,
        seeds=seeds,
        steps=base["steps"],
        batch=base["batch"],
        shortest=fastest,
        mappo_s=totals["mappo"],
        model_steps=model_steps,
        valid=base["valid"],
        validation_key=base["valid_key"],
    )


def checkpoint(root, design, method, seed, step):
    k = design["seeds"].index(seed)
    if step == design["groups"]["full"][method]["steps"][k]:
        return root / method / str(seed) / "best.npz"
    folder = "budget" if (root / "budget").is_dir() else "_candidates"
    return root / folder / method / str(seed) / f"{step}.npz"


def weights(root, spec, method, choice):
    return [
        checkpoint(root, spec, method, s, i)
        for s, i in zip(spec["seeds"], choice["steps"], strict=True)
    ]


def stack(nets):
    return jax.tree.map(lambda *xs: j.stack(xs), *nets)


def repeat(scene, n):
    return jax.tree.map(lambda x: j.broadcast_to(x, (n, *x.shape)), scene)


def scenes(n):
    return {
        s: task.scene(jax.random.fold_in(jax.random.key(TEST), k), n, s)
        for k, s in enumerate(("nominal", *SUITES))
    }


def summarize(data):
    by_seed = data["success"].mean((1, 2))
    return dict(
        mean=float(by_seed.mean()),
        sd=float(by_seed.std(ddof=1)),
        rates=by_seed.tolist(),
        counts=data["success"].sum((0, 2)).tolist(),
        reward=float(data["reward"].mean()),
        distance=float(data["distance"].mean()),
        travel=float(data["travel"].mean()),
        failures={k: int(data[k].sum()) for k in ("pair", "obstacle", "bounds")},
        incomplete=int((~data["reached"]).sum()),
    )


def comparisons(scores):
    pairs = {}
    for a, b in [
        ("supermimic", "mappo"),
        ("physical", "mappo"),
        ("mabptt", "mappo"),
        ("supermimic", "physical"),
        ("mabptt", "physical"),
        ("supermimic", "mabptt"),
        ("sm_frozen", "mabptt"),
        ("sm_frozen", "truncated"),
        ("truncated", "mabptt"),
        ("long_sm_frozen", "long_mabptt"),
        ("long_sm_frozen", "long_truncated"),
        ("long_truncated", "long_mabptt"),
        ("phase_value", "phase_cut"),
        ("phase_value", "sm_frozen"),
        ("phase_cut", "truncated"),
        ("long_phase_value", "long_phase_cut"),
        ("long_phase_value", "long_sm_frozen"),
        ("long_phase_cut", "long_truncated"),
    ]:
        if a in scores and b in scores:
            pairs[a + "-" + b] = evaluate.paired(scores[a]["rates"], scores[b]["rates"])
    return pairs


def movie(nets, scenarios, file, labels):
    # First training seed. The extreme case takes the first split decision, when available.
    record = jax.jit(evaluate.trace)
    names = ["nominal", "wind", "stress"]
    position, orientation, unsafe, targets, boxes = [], [], [], [], []
    chosen = []
    for name in names:
        s = scenarios[name]
        idx = 0
        if name == "stress":
            s = s._replace(wind=s.wind * 2.5)
            score = jax.jit(task.evaluate)
            wins = np.stack([score(nets[m], s)["success"] for m in nets])
            split = np.where(wins.min(0) != wins.max(0))[0]
            if split.size:
                idx = int(split[0])
        chosen.append(idx)
        one = jax.tree.map(lambda x: x[idx : idx + 1], s)
        targets.append(one.goals[0])
        boxes.append(one.boxes[0])
        row = [record(nets[m], one) for m in nets]
        position.append(np.stack([v[0] for v in row]))
        orientation.append(np.stack([v[1] for v in row]))
        unsafe.append(np.stack([v[2] for v in row]))
    np.savez_compressed(
        file,
        names=names,
        methods=labels,
        pos=position,
        quat=orientation,
        goals=np.stack(targets),
        boxes=np.stack(boxes),
        violation=unsafe,
        dt=0.02,
        indices=chosen,
    )
    return chosen


def films(root, out, scenarios):
    first = str(evaluate.read(root / "mappo" / "config.json")["seeds"][0])
    selections = {"primary": (arena.METHODS, arena.LABELS, "traces.npz")}
    if all((root / m).is_dir() for m in arena.EXTENDED):
        selections["extended"] = (
            ("mappo", *arena.EXTENDED),
            ("MAPPO 1.2k", "MA-BPTT 32k", "Frozen SM 32k", "Truncated 32k"),
            "extended.npz",
        )
    ids = {}
    for group, (methods, labels, file) in selections.items():
        nets = {m: nn.load(root / m / first / "best.npz") for m in methods}
        ids[group] = movie(nets, scenarios, out / file, labels)
    return ids


def test(root, out, n):
    spec = design(root)
    out.mkdir(exist_ok=True, parents=True)
    count = len(spec["seeds"])
    scenarios = scenes(n)
    trials = {k: repeat(s, count) for k, s in scenarios.items()}
    fly = jax.jit(jax.vmap(task.evaluate))
    # Precompute every choice before looking at a held-out case.
    results = {}
    raw = {}
    sweeps = {}
    ids = {}
    paired = {}
    tables = {}
    for case, methods in spec["groups"].items():
        scores = {}
        for method, choice in methods.items():
            paths = weights(root, spec, method, choice)
            digests = tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths)
            choice["sha256"] = digests
            if digests not in ids or case == "full":
                name = f"{case}__{method}"
                ids[digests] = name
                pi = stack([nn.load(p) for p in paths])
                measured = [jax.device_get(fly(pi, trials[k])) for k in SUITES]
                data = {key: np.stack([d[key] for d in measured], axis=1) for key in measured[0]}
                if not all(np.isfinite(x).all() for x in data.values()):
                    raise ValueError(name)
                for key, a in data.items():
                    raw[f"{name}__{key}"] = a
                results[name] = summarize(data)
                print(
                    name,
                    choice["last"],
                    results[name]["counts"],
                    round(results[name]["mean"], 5),
                    flush=True,
                )
                if case == "full":
                    success = np.asarray(fly(pi, trials["nominal"])["success"])[:, 0]
                    results[name]["nominal"] = success.tolist()
                    stress = trials["stress"]
                    rates = []
                    for strength in SWEEP:
                        if strength == 0.5:
                            won = data["success"][:, 2]
                        else:
                            trial = stress._replace(wind=stress.wind * (strength / 0.5))
                            won = np.asarray(fly(pi, trial)["success"])
                        rates.append(won.sum(-1).tolist())
                    sweeps[method] = rates
            choice["id"] = ids[digests]
            scores[method] = results[ids[digests]]
        tables[case] = scores
        paired[case] = comparisons(scores)
    idx = films(root, out, scenarios)
    np.savez_compressed(out / "outcomes.npz", seeds=spec["seeds"], suites=SUITES, **raw)
    nn.report(
        out / "scores.json",
        dict(
            **spec,
            key=TEST,
            backend=jax.default_backend(),
            n=n,
            sweep=SWEEP,
            sweep_counts=sweeps,
            comparisons=paired,
            results=tables,
            video_cases=idx,
        ),
    )


def audit(root, out):
    """Validate every chosen network alone and in a batch, including prefix choices."""
    spec = design(root)
    n = spec["valid"]
    batch = arena.validation(spec["seeds"], n)
    single = jax.jit(task.evaluate)
    scene = jax.tree.map(lambda x: x[0], batch)
    seen = set()
    rows = []
    for case, methods in spec["groups"].items():
        for method, choice in methods.items():
            paths = weights(root, spec, method, choice)
            if tuple(paths) in seen:
                continue
            seen.add(tuple(paths))
            history = evaluate.read(root / method / "history.json")
            nets = [nn.load(p) for p in paths]
            values = jax.device_get(train.validate(stack(nets), batch))
            for i, (seed, step, pi) in enumerate(
                zip(spec["seeds"], choice["steps"], nets, strict=True)
            ):
                point = jax.tree.map(lambda x: float(x.mean()), single(pi, scene))
                record = next(r for r in history if r["seed"] == seed and r["step"] == step)
                assert record["selected"]
                result = dict(method=method, seed=seed, step=step, case=case)
                for key, tol in [("success", 1 / n), ("reward", 0.015), ("travel", 0.01)]:
                    for kind, ref in (("history", record[key]), ("batch", values[key][i])):
                        diff = abs(float(ref) - point[key])
                        if not np.isfinite(diff) or diff > tol + 1e-8:
                            raise ValueError((case, method, seed, key, kind, ref, point[key]))
                        result[kind + "_" + key] = diff
                rows.append(result)
            print("verified", case, method, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    nn.report(out / "audit.json", dict(backend=jax.default_backend(), checks=rows))


def individual(root, out):
    """Independently replay the first seed without vmap over trained actors."""
    spec = evaluate.read(root / "scores.json")
    assert spec["key"] == TEST
    scenarios = scenes(spec["n"])
    n = spec["n"]
    fly = jax.jit(task.evaluate)
    seed = spec["seeds"][0]
    report = {}
    with np.load(root / "outcomes.npz", allow_pickle=False) as reference:
        assert tuple(reference["suites"]) == SUITES and reference["seeds"][0] == seed
        for name, pick in spec["groups"]["full"].items():
            net = nn.load(root / name / str(seed) / "best.npz")
            data = [jax.device_get(fly(net, scenarios[k])) for k in SUITES]
            row = {}
            for k in ("success", "pair", "obstacle", "bounds", "reached", "reward"):
                observed = np.stack([r[k] for r in data])
                saved = reference[pick["id"] + "__" + k][0]
                assert observed.shape == saved.shape == (len(SUITES), n)
                if k == "reward":
                    err = np.abs(observed - saved)
                    row.update(mean_absolute=float(err.mean()), max_absolute=float(err.max()))
                else:
                    row[k] = int((observed != saved).sum())
            report[name] = row
            print(name, row, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    nn.report(
        out / "individual.json", dict(backend=jax.default_backend(), seed=seed, n=n, results=report)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("test", "audit", "films", "individual"))
    p.add_argument("--release", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.stage == "individual":
        individual(args.release, args.out)
    elif args.stage == "films":
        args.out.mkdir(exist_ok=True, parents=True)
        print(films(args.release, args.out, scenes(8 if args.smoke else 256)))
    elif args.stage == "test":
        test(args.release, args.out, 8 if args.smoke else 256)
    else:
        audit(args.release, args.out)
