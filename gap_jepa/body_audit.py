"""Measure axis errors after flying on three known irregular opening families."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from flight import shapes, sim

from . import actor, report, suite
from . import visual_report as vr


@jax.jit
def run(params: dict, key: jax.Array, plans: dict, domain: float) -> dict:
    """Use the usual dynamics, render and score, retaining closest-approach pose."""
    from zuanfeng import physics

    result = shapes.fly(params, key, plans, size=256, mode="gap", domain=domain, record_states=True)
    x = result.pop("states")
    t = jnp.argmin(jnp.abs(x[..., 0]), axis=0)
    pose = x[t, jnp.arange(256)]
    result["offset"] = pose[:, 1:3]
    result["roll"] = physics.angles(pose)[:, 0]
    return result


METHODS = ("continue-jepa", "body-jepa", "continue-bc", "body-bc")
SPLITS = ("blind", "sealed", "stress")


def measure(root: Path | None, methods: list[str], splits: list[str]) -> dict:
    """Estimate nearest-wall pose without passing a safe centre to the actor."""
    result = {}
    for name in methods:
        release = None
        if root:
            release = root / ("body" if name.startswith("body") else "forecast")
        files = vr.paths(name, release)
        hashes = [report.digest(f) for f in files]
        if not release:
            for f in files:
                if json.loads(f.with_suffix(".json").read_text())["history"][-1]["step"] != 480:
                    raise ValueError(f"Incomplete run {f}")
        policies = [actor.load(f) for f in files]
        result[name] = {"sha": hashes}
        for split in splits:
            path = suite.scenario_file(Path("outputs"), split)
            views = sim.load_plans(path, 2048)
            for key in ("pos", "vel", "quat_xyzw", "thrust"):
                views[key] = views[key][:, :1]
            plans = jax.device_put(views)
            with np.load(path) as f:
                theta = f["safe_roll"]
                center = f["safe_center"]
            c, s = np.cos(theta), np.sin(theta)
            result[name][split] = {}
            for domain in report.DOMAIN:
                scores = []
                for p in policies:
                    chunks = []
                    for i in range(0, 2048, 256):
                        key = jax.random.fold_in(
                            jax.random.key(report.ENVIRONMENT.get(split, 403)), i
                        )
                        data = jax.tree.map(lambda a: a[i : i + 256], plans)
                        chunks.append(jax.device_get(run(p, key, data, domain)))
                    scores.append(jax.tree.map(lambda *r: np.concatenate(r), *chunks))
                rows = jax.tree.map(lambda *a: np.stack(a), *scores)
                if not rows["valid"].all():
                    raise ValueError("Invalid flight")
                # The sensor computation above never receives either reference.
                q = rows["offset"] - center
                fields = {
                    "long_mm": 1.0e3 * (c * q[..., 0] + s * q[..., 1]),
                    "short_mm": 1.0e3 * (-s * q[..., 0] + c * q[..., 1]),
                    "roll_deg": np.rad2deg(np.arccos(np.abs(np.cos(rows["roll"] - theta)))),
                }
                metrics = {
                    key: np.percentile(np.abs(value), [50, 90]).tolist()
                    for key, value in fields.items()
                }
                metrics.update(
                    success=rows["success"].sum(-1).tolist(),
                    outcomes=hashlib.sha256(rows["success"].tobytes()).hexdigest(),
                )
                result[name][split][str(domain)] = metrics
                print(name, split, domain, metrics, flush=True)
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    a.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--release", type=Path)
    args = a.parse_args()
    results = measure(args.release, args.methods, args.splits)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
