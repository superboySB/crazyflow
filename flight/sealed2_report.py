"""Rebuild and check the paired single-policy and ensemble maze evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from gap_jepa.report import compare

from . import sealed2

BATCH = 256
SEEDS = tuple(range(61, 66))
DOMAINS = (0.25, 1.0)
BASE = {
    "original-bc": ("gc-rgb-nohist-long", "bc"),
    "mixed-bc": ("shapes/mixbc", "bc"),
    "wm-cem": ("shapes/cem", "cem"),
    "bc-closed": ("osjg/mixed", "bc"),
    "jepa-closed": ("osjg/mixed", "hybrid"),
    "bc-wing": ("osjg/wing", "bc"),
    "jepa-wing": ("osjg/wing", "hybrid"),
    "bc-extra": ("osjg/motion", "bc"),
    "jepa-extra": ("osjg/motion", "hybrid"),
    "motion": ("osjg/motion", "motion"),
}
SPATIAL = {
    f"{stage}-{key}": (f"osjg/{stage}", arm)
    for stage in ("crop", "retrain")
    for key, arm in [("bc", "bc"), ("jepa", "hybrid")]
}
NEW = {**SPATIAL, "crop-no": ("osjg/crop-no", "hybrid")}
METHODS = {**BASE, **NEW}
VOTE = ("bc-extra", "jepa-extra", *SPATIAL)


def digest(path: Path) -> str:
    """Hash the exact actor used to fly."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(data: Path, name: str) -> list[Path]:
    """Require complete training histories before opening learned checkpoints."""
    folder, arm = METHODS[name]
    paths = [data / f"{folder}/{arm}-{seed}.npz" for seed in SEEDS]
    if folder.startswith("osjg"):
        for path in paths:
            info = json.loads(path.with_suffix(".json").read_text())
            if info["args"]["steps"] != info["history"][-1]["step"]:
                raise ValueError(f"Unfinished selection at {path}")
    return paths


COMMON = ("success", "passed", "crossed", "grounded", "contact")
SINGLE = (*COMMON, "centered_hit", "aligned_hit")
QUANTITIES = (
    "normal_error",
    "side_error",
    "roll_error",
    "cross_speed",
    "peak_rate",
    "end_tilt",
    "command_rms",
)
PAIRS = (
    ("crop-jepa", "crop-bc"),
    ("crop-jepa", "crop-no"),
    ("crop-jepa", "retrain-jepa"),
    ("crop-jepa", "jepa-extra"),
    ("crop-jepa", "bc-extra"),
    ("crop-jepa", "wm-cem"),
    ("crop-jepa", "mixed-bc"),
    ("crop-bc", "retrain-bc"),
    ("retrain-jepa", "retrain-bc"),
    ("crop-no", "crop-bc"),
    ("retrain-jepa", "jepa-extra"),
    ("retrain-bc", "bc-extra"),
    ("jepa-extra", "bc-extra"),
    ("motion", "jepa-extra"),
    ("wm-cem", "mixed-bc"),
)


def check_inputs(root: Path, gates: dict[str, np.ndarray]) -> dict:
    """Prohibit reusing any prior start position and velocity, rounded to 1e-5 SI."""
    wanted = ["flights", "pilot", "test"]
    sources = [Path("trajectory/data") / f"{tag}.npz" for tag in wanted]
    sources += [
        root / f"osjg/{d}/{tag}.npz"
        for d in ("tight", "wings", "pockets")
        for tag in ("flights", "pilot")
    ]
    sources += [root / f"osjg/{d}.npz" for d in ("blind", "sealed")]

    def signatures(d: dict) -> set:
        data = np.concatenate([d[k][:, 0] for k in ("pos", "vel")], axis=1)
        return set(map(tuple, data.round(5)))

    new = signatures(gates)
    if len(new) != sealed2.N:
        raise ValueError("Repeated starts in test")
    result = {}
    for path in sources:
        with np.load(path) as src:
            inputs = signatures(src)
            if new & inputs:
                raise ValueError(f"Unexpected overlap: {path}")
            result[str(path)] = len(inputs)
    return result


def verify_pairing(root: Path) -> dict:
    """Check same-initialization comparisons and the one-factor transfer ablation."""
    out = {}
    for seed in SEEDS:
        options = {}
        for name in NEW:
            prefix, arm = METHODS[name]
            rec = json.loads((root / f"{prefix}/{arm}-{seed}.json").read_text())
            cfg = rec["args"].copy()
            if cfg["steps"] != rec["history"][-1]["step"] or cfg["seed"] != seed:
                raise ValueError(f"Unfinished {name}-{seed}")
            if cfg.pop("spatial", False) != name.startswith("crop") or cfg.pop("aux") != (
                0.02 if name.endswith("jepa") else 0.0
            ):
                raise ValueError(f"Unexpected training objective {name}")
            if digest(Path(cfg.pop("init"))) != digest(root / f"osjg/motion/{arm}-{seed}.npz"):
                raise ValueError(f"Unexpected initialization {name}")
            cfg.pop("out")
            cfg.pop("name")
            options[name] = cfg
        if not all(x == options["crop-jepa"] for x in options.values()):
            raise ValueError(f"Training protocol changed across conditions for {seed}")
        out[str(seed)] = options["crop-jepa"]
    return out


def compare_sets(a: np.ndarray, names: tuple[str, ...]) -> dict:
    """Bootstrap paired starts, always retaining all trained seeds of that start."""
    idx = np.random.default_rng(321).integers(0, sealed2.N, (4096, sealed2.N), dtype=np.int32)
    results = {}
    for lhs, rhs in PAIRS:
        if lhs not in names or rhs not in names:
            continue
        for j, domain in enumerate(DOMAINS):
            x = a[names.index(lhs), j]
            y = a[names.index(rhs), j]
            results.setdefault(str(domain), {})[lhs + " minus " + rhs] = compare(x, y, idx)
    return results


def summarize(a: dict, names: tuple[str, ...], vote: bool) -> dict:
    """Reconstruct successes and diagnose touching, missing and individual geometric fixes."""
    prefix = "vote_" if vote else ""
    size = 1 if vote else len(SEEDS)
    f = {k: a[prefix + k] for k in (COMMON if vote else SINGLE)}
    if not all(
        v.shape == (len(names), len(DOMAINS), size, sealed2.N) and v.dtype == bool
        for v in f.values()
    ):
        raise ValueError("Incomplete paired data")
    np.testing.assert_array_equal(
        f["success"], f["crossed"] & f["passed"] & ~f["contact"] & ~f["grounded"]
    )
    rows = {}
    for i, name in enumerate(names):
        for j, domain in enumerate(DOMAINS):
            s = f["success"][i, j]
            d = {k: int(f[k][i, j].sum()) for k in COMMON}
            d.update(
                total=int(s.size),
                by_seed=s.sum(1).tolist(),
                by_family={
                    kind: int(s[:, a["family"] == 15 + t].sum())
                    for t, kind in enumerate(sealed2.NAMES)
                },
            )
            if not vote:
                hit = f["contact"][i, j]
                x = f["centered_hit"][i, j]
                y = f["aligned_hit"][i, j]
                d["contact_partition"] = {
                    "center_only": int((hit & ~x & y).sum()),
                    "attitude_only": int((hit & x & ~y).sum()),
                    "either": int((hit & ~x & ~y).sum()),
                    "neither": int((hit & x & y).sum()),
                }
            rows.setdefault(str(domain), {})[name] = d
    return dict(counts=rows, comparisons=compare_sets(f["success"], names))


def collect(root: Path, out: Path) -> None:
    """Pack every rollout, checking exact checkpoint identity and label tests."""
    src = root / "shapes/sealed2"
    with np.load(root / "osjg/sealed2.npz") as f:
        scene = dict(f)
    for k, v in sealed2.gates().items():
        np.testing.assert_array_equal(scene[k], v, err_msg=k)
    arrays = {k: scene[k] for k in ["family", "sample_id"]}
    arrays.update(methods=list(METHODS), votes=VOTE, seeds=SEEDS, domains=DOMAINS)
    report = dict(
        shape_seed=sealed2.SEED,
        environment_seed=sealed2.ENVIRONMENT,
        batch=BATCH,
        start_checks=check_inputs(root, scene),
        training=verify_pairing(root),
        hashes={},
        probes={},
        telemetry={},
    )
    for name in METHODS:
        hashes = [digest(path) for path in files(root, name)]
        report["hashes"][name] = hashes
        audit = json.loads((src / f"{name}-audit.json").read_text())
        if audit["sha256"] != hashes:
            raise ValueError(f"Probe model mismatch: {name}")
        report["probes"][name] = audit["records"]
    for vote, names in [(False, tuple(METHODS)), (True, VOTE)]:
        tags = ("vote",) if vote else SEEDS
        shape = (len(names), len(DOMAINS), len(tags), sealed2.N)
        flags = {k: np.empty(shape, dtype=bool) for k in (COMMON if vote else SINGLE)}
        for i, name in enumerate(names):
            for j, domain in enumerate(DOMAINS):
                rows = []
                for s, tag in enumerate(tags):
                    path = src / f"{name}-{tag}-{domain}.npz"
                    with np.load(path) as archive:
                        d = dict(archive)
                    expected = report["hashes"][name]
                    np.testing.assert_array_equal(d["sha256"], expected if vote else [expected[s]])
                    for k in ("sample_id", "family"):
                        np.testing.assert_array_equal(scene[k], d[k])
                    if (
                        d["batch"] != BATCH
                        or d["shape_seed"] != sealed2.SEED
                        or d["seed"] != sealed2.ENVIRONMENT
                        or d["domain"] != domain
                    ):
                        raise ValueError(f"Scenario mismatch: {path}")
                    if not d["valid"].all() or not np.isfinite(d["clearance"][d["crossed"]]).all():
                        raise ValueError(f"Invalid flight: {path}")
                    d["contact"] = d["crossed"] & (d["clearance"] <= 0)
                    for k, table in flags.items():
                        table[i, j, s] = d[k]
                    rows.append(d)
                if not vote:
                    metrics = {q: np.concatenate([d[q] for d in rows]) for q in QUANTITIES}
                    report["telemetry"].setdefault(str(domain), {})[name] = {
                        k: np.percentile(v, [50, 95]).round(6).tolist() for k, v in metrics.items()
                    }
        arrays.update({("vote_" if vote else "") + k: v for k, v in flags.items()})
        report["vote" if vote else "single"] = summarize(arrays, names, vote)
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "sealed2.npz", **arrays)
    report["sha256"] = digest(out / "sealed2.npz")
    (out / "sealed2.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def verify_release(root: Path, out: Path, doc: dict) -> None:
    """Match all published policies and the latency measurement to the flight log."""
    count = 0
    for name in METHODS:
        folder = "spatial" if name in NEW else "osjg"
        seeds = SEEDS[:1] if name in ("bc-closed", "mixed-bc", "wm-cem") else SEEDS
        for i, seed in enumerate(seeds):
            path = root / folder / f"{name}-{seed}.npz"
            if name == "original-bc":
                path = root / "gc-rgb-nohist-long" / f"bc-{seed}.npz"
            if digest(path) != doc["hashes"][name][i]:
                raise ValueError(f"Checkpoint mismatch: {path}")
            count += 1
    timing = json.loads((out / "sealed2-latency.json").read_text())
    names = {"bc": "original-bc", "cem": "wm-cem", "jepa": "jepa-extra", "crop": "crop-jepa"}
    if timing["sha256"] != {k: doc["hashes"][name][0] for k, name in names.items()}:
        raise ValueError("Timing and closed-loop policy weights differ")
    print("Verified published policies", count)


def check(out: Path, release: Path | None = None) -> None:
    """Recompute episode pairings, failure decomposition and intervals on CPU."""
    doc = json.loads((out / "sealed2.json").read_text())
    if release:
        verify_release(release, out, doc)
    if (doc["shape_seed"], doc["environment_seed"], doc["batch"]) != (
        sealed2.SEED,
        sealed2.ENVIRONMENT,
        BATCH,
    ):
        raise ValueError("Mismatched sampling protocol")
    if digest(out / "sealed2.npz") != doc["sha256"]:
        raise ValueError("Changed raw flags")
    with np.load(out / "sealed2.npz") as f:
        a = dict(f)
    truth = sealed2.gates()
    for k, v in (
        ("methods", list(METHODS)),
        ("votes", VOTE),
        ("seeds", SEEDS),
        ("domains", DOMAINS),
        ("family", truth["family"]),
        ("sample_id", truth["sample_id"]),
    ):
        np.testing.assert_array_equal(a[k], v)
    for name in METHODS:
        probes = doc["probes"][name]
        expected = set(map(str, SEEDS)) | ({"vote"} if name in VOTE else set())
        if set(probes) != expected:
            raise ValueError("Missing causal probe")
        for p in probes.values():
            if (
                p["prefix_max"]
                or p["neighbor_max"]
                or p["poison_max"]
                or p["blackout_rp_rms"] <= 0.0
            ):
                raise ValueError("Failed causal probe")
    for tag, group in [("single", tuple(METHODS)), ("vote", VOTE)]:
        computed = summarize(a, group, tag == "vote")
        if computed["counts"] != doc[tag]["counts"]:
            raise ValueError("Incorrect success or failure counts")
        for dom, pairs in computed["comparisons"].items():
            for pair, data in pairs.items():
                for k, v in data.items():
                    np.testing.assert_allclose(doc[tag]["comparisons"][dom][pair][k], v)
        for name in group:
            print(tag, name, *[computed["counts"][str(d)][name]["success"] for d in DOMAINS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--release", type=Path, help="Check published actor and timing hashes")
    parser.add_argument("--out", type=Path, default=Path("flight/results/shapes"))
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.out)
    check(args.out, args.release)
