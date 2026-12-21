"""Reproduce paired closed-loop gap training and lock the independent test protocol."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from . import pulse_data, pulse_holdout, report

WORK = Path("outputs/pulse")
ROOT = Path("flight/results/pulse")
SEEDS = report.SEEDS
DOMAIN = report.DOMAIN
STEPS = 880
N = 2048
BATCH = 256
# Auxiliary JEPA scale, physical approach cost, four-command prediction scale,
# paired-edge observer. Each matched pair uses an identical observation layout.
RECIPES = {
    "bc": (0.0, 0.0, 0.0, False),
    "jepa": (0.02, 0.0, 0.0, False),
    "guidance": (0.0, 0.85, 0.0, False),
    "transit": (0.02, 0.85, 0.75, False),
    "bank": (0.0, 0.0, 0.0, True),
    "field": (0.06, 0.0, 0.0, True),
}
MATCH = {"jepa": "bc", "transit": "guidance", "field": "bank"}
CONTROLS = ("initial", "mixed-bc", "wm-cem")
METHODS = (*RECIPES, *CONTROLS)
SPLITS = {"test": pulse_holdout.SIMULATION, "previous": 4403, "convex": 403}
DATA_HASH = "2f6cb275aa78f7a175cbeffc632ba670a73d6b6c635f50df08c4e3b3e9c7b07a"


def source(name: str, seed: int, *, release: bool = False) -> Path:
    """Resolve original training paths or the public replay inputs."""
    if name in RECIPES:
        return (ROOT if release else WORK / name) / f"{name}-{seed}.npz"
    if name == "initial":
        return Path("flight/results/body") / f"body-bc-{seed}.npz"
    return (
        Path("flight/results/osjg" if seed == 61 else "flight/results/holdout")
        / f"{name}-{seed}.npz"
    )


def plans(split: str) -> Path:
    """A single prospective split and two known distributions for regressions."""
    if split == "convex":
        return Path("trajectory/data/test.npz")
    return WORK / f"{split}.npz"


def starts(data: dict) -> set:
    """Six-dimensional starts rounded to ten micrometres and equivalent velocity units."""
    state = np.concatenate((data["pos"][:, 0], data["vel"][:, 0]), axis=1)
    return set(map(tuple, state.round(5)))


def audit() -> dict:
    """Require the complete unfiltered cohort, with disjoint training and pilot starts."""
    paths = {k: plans(k) for k in ("train", "pilot", *SPLITS)}
    paths["flights"] = Path("trajectory/data/flights.npz")
    if report.digest(paths["test"]) != DATA_HASH:
        raise ValueError("Holdout does not match the predeclared archive")
    paths["teacher_pilot"] = Path("trajectory/data/pilot.npz")
    old = Path("outputs/osjg")
    past = [old / f"{k}.npz" for k in ("blind", "sealed", "sealed2", "stress")]
    past.extend(
        old / group / f"{k}.npz"
        for group in ("fresh", "pockets", "tight", "wings")
        for k in ("flights", "pilot")
    )
    paths.update({str(path.relative_to(old)): path for path in past if path.exists()})
    cohorts = {}
    info = {}
    for k, f in paths.items():
        with np.load(f) as data:
            cohort = starts(data)
            if len(cohort) != len(data["pos"]):
                raise ValueError(f"Repeated start {f}")
            if k == "test":
                np.testing.assert_array_equal(data["sample_id"], np.arange(N))
                np.testing.assert_array_equal(np.bincount(data["family"] - 23), [512] * 4)
                if int(data["shape_seed"]) != pulse_holdout.SEED:
                    raise ValueError("Wrong shape generator")
            if k in ("train", "pilot", "test"):
                for old, samples in cohorts.items():
                    if not cohort.isdisjoint(samples):
                        raise ValueError(f"Overlapping starts {old} and {k}")
            elif not cohort.isdisjoint(cohorts["test"]):
                raise ValueError(f"Teacher or previous starts in the blind test {f}")
        info[k] = dict(size=len(cohort), sha=report.digest(f))
        cohorts[k] = cohort
    return info


def prepare() -> None:
    """The previous held-out benchmark is now a known development cohort."""
    from flight import sealed3

    WORK.mkdir(exist_ok=True, parents=True)
    for k, n, seed in (
        ("train", 32768, pulse_data.TRAIN_SEED),
        ("pilot", N, pulse_data.PILOT_SEED),
    ):
        np.savez(plans(k), **pulse_data.plans(n, seed))
    np.savez(plans("test"), **pulse_holdout.plans())
    np.savez(plans("previous"), **sealed3.gates())
    print(audit())


def train(name: str, seeds: list[int]) -> None:
    """Identical optimizer, rollouts and selection; only designated ablations vary."""
    aux, approach, transit, bank = RECIPES[name]
    for seed in seeds:
        command = [
            sys.executable,
            "-u",
            "-m",
            "gap_jepa.train",
            "--init",
            str(source("initial", seed)),
            "--out",
            str(WORK / name),
            "--name",
            f"{name}-{seed}",
            "--seed",
            str(seed),
            "--train",
            str(plans("train")),
            "--pilot",
            str(plans("pilot")),
            "--mix",
            ".10",
            "--steps",
            str(STEPS),
            "--interval",
            "110",
            "--batch",
            "96",
            "--straight",
            "--body",
            "--aux",
            str(aux),
            "--lr",
            ".00024",
            "--reserve",
            ".020",
            "--domain",
            "1",
            "--exposure",
            ".16",
            "--randomize",
            "--spatial",
            "--approach",
            str(approach),
            "--transit",
            str(transit),
        ]
        if bank:
            command.append("--bank")
        subprocess.run(command, check=True)


def specification() -> dict:
    """Check complete schedules, matching weights and selected pilot records."""
    records = {}
    scores = {}
    hashes = {name: [report.digest(source(name, s)) for s in SEEDS] for name in METHODS}
    for name, recipe in RECIPES.items():
        records[name] = []
        for i, s in enumerate(SEEDS):
            f = source(name, s)
            record = json.loads(f.with_suffix(".json").read_text())
            cfg = record["args"]
            expected = dict(
                seed=s,
                steps=STEPS,
                batch=96,
                interval=110,
                straight=True,
                spatial=True,
                body=True,
                lr=0.00024,
                reserve=0.020,
                domain=1.0,
                exposure=0.16,
                randomize=True,
                mix=0.10,
                clearance=1.0,
                kinematics=0.0,
                clearance_transition=0.0,
                resume_predictor=False,
                train=str(plans("train")),
                pilot=str(plans("pilot")),
            )
            if any(cfg[k] != v for k, v in expected.items()):
                raise ValueError(f"Mismatched setting {f}")
            if (
                cfg["aux"],
                cfg.get("approach", 0.0),
                cfg.get("transit", 0.0),
                cfg.get("bank", False),
            ) != recipe:
                raise ValueError(f"Wrong treatment {f}")
            if report.digest(Path(cfg["init"])) != hashes["initial"][i]:
                raise ValueError(f"Initial policy differs {f}")
            hist = record["history"]
            if [r["step"] for r in hist] != [0, 1, 10, *range(110, STEPS + 1, 110)]:
                raise ValueError(f"Training incomplete {f}")
            best = max(hist, key=lambda r: (r["pilot"], r["clearance"]))
            record.update(selected=best["step"], initial_sha=hashes["initial"][i])
            records[name].append(record)
        scores[name] = sum(max(r["pilot"] for r in entry["history"]) for entry in records[name])
    for treatment, control in MATCH.items():
        for a, b in zip(records[treatment], records[control], strict=True):
            for key in ("pilot", "clearance"):
                if a["history"][0][key] != b["history"][0][key]:
                    raise ValueError(f"Initial rollout mismatch {control}")
    best = max(MATCH, key=scores.get)
    return dict(
        sha=hashes,
        records=records,
        scores=scores,
        jepa=best,
        control=MATCH[best],
        strongest_bc=max(MATCH.values(), key=scores.get),
        methods=list(METHODS),
        seeds=list(SEEDS),
        domain=list(DOMAIN),
        splits=SPLITS,
        archives=audit(),
    )


def freeze() -> None:
    """Lock both the deployment choice and every comparator, before any held-out flight."""
    spec = specification()
    f = WORK / "freeze.json"
    if f.exists() and json.loads(f.read_text()) != spec:
        raise ValueError("A different experiment has already been frozen")
    f.write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")
    print(
        "Selected from pilot", spec["scores"], spec["jepa"], spec["control"], spec["strongest_bc"]
    )


def fly(
    methods: list[str], splits: list[str], release: bool, seeds: tuple[int, ...] = SEEDS
) -> None:
    """Never give a policy a training label, prior trajectory or geometric witness."""
    lock = (ROOT if release else WORK) / "freeze.json"
    routes = {s: plans(s) for s in splits}
    files = {name: [source(name, s, release=release) for s in seeds] for name in methods}
    evaluate(WORK, lock, routes, files, seeds, release=release)


def evaluate(
    work: Path, lock: Path, routes: dict, policies: dict, seeds: tuple, *, release: bool
) -> None:
    """Re-fly specified frozen checkpoints with common random numbers."""
    from functools import partial

    import jax
    import jax.numpy as jnp

    from flight import cem, shapes
    from zuanfeng import physics

    from . import actor

    spec = json.loads(lock.read_text())
    dest = work / ("replay" if release else "logs")
    dest.mkdir(exist_ok=True, parents=True)

    @partial(jax.jit, static_argnames=("mode",))
    def run(p: dict, key: jax.Array, batch: dict, d: float, mode: str) -> dict:
        rows = shapes.fly(p, key, batch, size=BATCH, mode=mode, domain=d, record_states=True)
        x = rows.pop("states")
        closest = x[jnp.abs(x[..., 0]).argmin(0), jnp.arange(BATCH)]
        rows["speed"] = jnp.linalg.norm(closest[:, 7:10], axis=-1)
        rows["roll"] = physics.angles(closest)[:, 0]
        rows["offset"] = closest[:, 1:3]
        return rows

    for name, files in policies.items():
        expected = [spec["sha"][name][SEEDS.index(s)] for s in seeds]
        if [report.digest(f) for f in files] != expected:
            raise ValueError(f"Changed policy {name}")
        mode = "cem" if name == "wm-cem" else "gap"
        nets = [(cem if mode == "cem" else actor).load(f) for f in files]
        for split, f in routes.items():
            if report.digest(f) != spec["archives"][split]["sha"]:
                raise ValueError(f"Dataset changed {split}")
            with np.load(f) as data:
                inputs = {
                    k: data[k][:, :1] if k in ("pos", "vel") else data[k]
                    for k in ("pos", "vel", "vertices", "nverts")
                }
                inputs = jax.device_put(inputs)
                ids = data["sample_id"]
                family = data["family"] if "family" in data else data["nverts"]
                witness = (
                    (data["safe_center"], data["safe_roll"]) if "safe_center" in data else None
                )
            domains = []
            for domain in DOMAIN:
                outputs = []
                for p in nets:
                    chunks = []
                    for i in range(0, N, BATCH):
                        key = jax.random.fold_in(jax.random.key(spec["splits"][split]), i)
                        batch = jax.tree.map(lambda x: x[i : i + BATCH], inputs)
                        chunks.append(jax.device_get(run(p, key, batch, domain, mode)))
                    outputs.append(jax.tree.map(lambda *x: np.concatenate(x), *chunks))
                domains.append(jax.tree.map(lambda *x: np.stack(x), *outputs))
            rows = jax.tree.map(lambda *x: np.stack(x), *domains)
            if witness:
                center, roll = witness
                c, s = np.cos(roll), np.sin(roll)
                dy, dz = np.moveaxis(rows["offset"] - center, -1, 0)
                rows["wide_mm"] = np.abs(c * dy + s * dz) * 1000
                rows["short_mm"] = np.abs(c * dz - s * dy) * 1000
                rows["bank_deg"] = np.rad2deg(np.arccos(np.abs(np.cos(rows["roll"] - roll))))
            del rows["roll"], rows["offset"]
            if [report.digest(f) for f in files] != expected:
                raise ValueError("Weights changed during evaluation")
            suffix = "" if tuple(seeds) == tuple(SEEDS) else "-" + "-".join(map(str, seeds))
            if release:
                print(name, split, rows["success"].sum((1, 2)), flush=True)
            np.savez_compressed(
                dest / f"{name}-{split}{suffix}.npz",
                seeds=seeds,
                **rows,
                method=name,
                split=split,
                ids=ids,
                family=family,
                lock=report.digest(lock),
            )
            print("Saved", name, split, rows["success"].size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("data", "train", "freeze", "fly"))
    p.add_argument("--methods", nargs="+", choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    p.add_argument("--release", action="store_true")
    args = p.parse_args()
    if args.stage == "data":
        prepare()
    elif args.stage == "train":
        for name in args.methods or RECIPES:
            train(name, args.seeds)
    elif args.stage == "freeze":
        freeze()
    else:
        methods = args.methods or METHODS
        if args.release and not args.methods:
            methods = [
                m for m in METHODS if all(source(m, s, release=True).exists() for s in args.seeds)
            ]
        fly(methods, args.splits, args.release, tuple(args.seeds))
