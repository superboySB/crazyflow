"""Audit the archived paired rollouts, training metadata and model files. NumPy only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

BUNDLE = Path(__file__).parent / "results"
BASE = ["bc", "inverse", "jepa", "hybrid"]
PILOTS = {
    "narrow-nohist": ["bc", "hybrid"],
    **{f"{t}-short": ["bc", "jepa", "hybrid"] for t in ["gc", "narrow"]},
    **{f"{t}-low": ["inverse", "jepa", "hybrid"] for t in ["gc", "narrow"]},
    "gc-rgb-short": ["bc", "hybrid"],
    "gc-nohist": ["bc", "hybrid"],
    "gc-rgb-nohist": ["bc", "hybrid"],
    "gc-action": ["hybrid"],
    "gc-rgb-action": ["hybrid"],
    "gc-servo": ["smooth", "servo"],
}
LONG = {
    "narrow-nohist-long": ["bc", "hybrid"],
    "narrow-long": BASE,
    "gc-long": BASE,
    "gc-nohist-long": BASE,
    "gc-rgb-nohist-long": BASE,
    "gc-action-long": ["jepa", "hybrid"],
    "gc-rgb-action-long": ["jepa", "hybrid"],
    "gc-servo-long": ["smooth", "servo"],
}
REFERENCES = {"gc": ["teacher", "straight"], "narrow": ["teacher", "raw"]}


INTERVENTIONS = {
    "gc-long": "bc",
    "gc-nohist-long": "bc",
    "gc-rgb-nohist-long": "bc",
    "gc-action-long": "hybrid",
    "gc-rgb-action-long": "hybrid",
}


def interval(d: np.ndarray) -> list[float]:
    """Paired bootstrap on training seeds and scenes. Each scene is shared by every seed."""
    rng = np.random.default_rng(20261214)
    # Collapse identical per-scene vectors before drawing multinomial counts.
    values, counts = np.unique(d.T, axis=0, return_counts=True)
    seeds = rng.multinomial(d.shape[0], [1 / d.shape[0]] * d.shape[0], size=10000)
    scenes = rng.multinomial(d.shape[1], counts / d.shape[1], size=10000)
    draws = (seeds @ values.T * scenes).sum(1) / d.size
    return np.round(100 * np.quantile(draws, [0.025, 0.975]), 2).tolist()


def read_score(
    path: Path, size: int, replay: Path | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check event consistency and optionally compare each episode with a new flight."""
    with np.load(path) as f:
        success = f["success"]
        assert success.shape == (size,) and success.dtype == bool
        np.testing.assert_array_equal(
            success, f["valid"] & f["passed"] & ~f["grounded"] & (f["clearance"] > 0)
        )
        if replay:
            with np.load(replay / path.parent.name / path.name) as other:
                np.testing.assert_array_equal(success, other["success"])
        return success.astype(int), f["kind"], f["height"]


def row(hits: np.ndarray, kind: np.ndarray, height: np.ndarray) -> dict:
    """Break down the success matrix by seed, shape and aperture height."""
    rates = {int(k): round(100 * hits[:, kind == k].mean(), 2) for k in np.unique(kind)}
    heights = {
        int(round(h * 1000)): round(100 * hits[:, height == h].mean(), 2)
        for h in np.unique(height)
        if h > 0
    }
    return dict(
        hits=int(hits.sum()),
        n=hits.size,
        percent=round(100 * hits.mean(), 2),
        by_seed=hits.sum(1).tolist(),
        by_kind_pct=rates,
        by_height_pct=heights,
    )


def contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Count wins and losses against a paired baseline."""
    d = a - b
    return dict(
        pp=round(100 * d.mean(), 2),
        ci95=interval(d),
        gains=int((d > 0).sum()),
        losses=int((d < 0).sum()),
        by_seed=d.sum(1).tolist(),
    )


def audit(root: Path, replay: Path | None = None) -> dict:
    """Validate teacher, student and intervention results and compute paired effects."""
    result = {}
    outcomes = {}
    layout = {}
    for task, names in REFERENCES.items():
        for name in names:
            path = root / f"{task}-references" / f"{name}.npz"
            y, k, h = read_score(path, 2048, replay)
            layout.setdefault((task, 2048), (k, h))
            for orig, got in zip(layout[task, 2048], (k, h), strict=True):
                np.testing.assert_array_equal(orig, got)
            result[f"{task}/{name}"] = row(y[None], k, h)
    for group, arms in (PILOTS | LONG).items():
        task = group.split("-")[0]
        seeds, size, steps = ([51], 1024, 400) if group in PILOTS else (range(61, 66), 2048, 3200)
        for arm in arms:
            hits, probes = [], []
            for seed in seeds:
                name = f"{arm}-{seed}"
                path = root / group / f"{name}.json"
                meta = json.loads(path.read_text())
                assert meta["arm"] == arm and meta["seed"] == seed
                assert meta["history"][-1]["step"] == meta["args"]["steps"] == steps
                assert meta["args"]["batch"] == 128 and meta["args"]["lr"] == 0.001
                assert all(np.isfinite(x) for entry in meta["history"] for x in entry.values())
                probes.append(meta["probe"])
                with np.load(path.with_suffix(".npz")) as p:
                    assert all(np.isfinite(p[key]).all() for key in p.files)
                    assert ("image.weight" in p) == bool(meta["args"].get("pixels"))
                    masked = meta["args"].get("no_history") or meta["args"].get("no_prev")
                    assert (not p["action.weight"].any()) == bool(masked)
                record = root / f"{group}-student" / f"{name}.npz"
                y, k, h = read_score(record, size, replay)
                layout.setdefault((task, size), (k, h))
                for orig, got in zip(layout[task, size], (k, h), strict=True):
                    np.testing.assert_array_equal(orig, got)
                hits.append(y)
            tag = f"{group}/{arm}"
            outcomes[tag] = np.stack(hits)
            result[tag] = row(outcomes[tag], k, h)
            result[tag]["probe"] = {
                key: round(float(np.mean([v[key] for v in probes])), 7) for key in probes[0]
            }
    comparisons = {}

    def compare(a: str, b: str) -> None:
        comparisons[f"{a} vs {b}"] = contrast(outcomes[a], outcomes[b])

    for group, arms in LONG.items():
        if group == "narrow-nohist-long":
            compare(group + "/hybrid", group + "/bc")
            compare(group + "/bc", "narrow-long/bc")
            continue
        if "smooth" in arms:
            compare(group + "/servo", group + "/smooth")
            continue
        compare(group + "/hybrid", group + "/jepa")
        control = group.replace("-action-", "-nohist-")
        for arm in ["jepa", "hybrid"]:
            compare(group + "/" + arm, control + "/bc")
            compare(group + "/" + arm, control + "/inverse")
            if group != control:
                compare(group + "/" + arm, control + "/" + arm)
    compare("gc-nohist-long/bc", "gc-long/bc")
    compare("gc-rgb-nohist-long/bc", "gc-nohist-long/bc")
    compare("gc-rgb-action-long/hybrid", "gc-action-long/hybrid")
    for group, arm in INTERVENTIONS.items():
        for mode in ("blind", "zero"):
            hits = []
            for seed in range(61, 66):
                path = root / f"{group}-{mode}" / f"{arm}-{seed}.npz"
                y, k, h = read_score(path, 2048, replay)
                np.testing.assert_array_equal(k, layout["gc", 2048][0])
                hits.append(y)
            tag = f"{group}/{arm}-{mode}"
            outcomes[tag] = np.stack(hits)
            result[tag] = row(outcomes[tag], k, h)
            compare(tag, group + "/" + arm)
    return dict(metrics=result, contrasts=comparisons)


def main() -> None:
    """Check the optional checksum manifest before reporting the experimental results."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BUNDLE)
    p.add_argument("--replay", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    if (a.root / "manifest.sha256").exists():
        for line in (a.root / "manifest.sha256").read_text().splitlines():
            digest, path = line.split("  ")
            if hashlib.sha256((a.root / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {path}")
    res = audit(a.root, a.replay)
    if a.json:
        a.json.write_text(json.dumps(res, indent=2, allow_nan=False) + "\n")
    for name, v in res["metrics"].items():
        print(f"{name:30} {v['hits']:5}/{v['n']:<5} {v['percent']:5.2f}% {v['by_seed']}")
    for name, v in res["contrasts"].items():
        print(f"{name:58} {v['pp']:+.2f} pp {v['ci95']}")


if __name__ == "__main__":
    main()
