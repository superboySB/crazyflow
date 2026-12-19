"""Rebuild the previous stage's training layout from the published policies."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from . import report
from .visual_report import OLD


def restore(source: Path, out: Path, *, spatial: bool = False) -> None:
    """Materialize only the start policies and metadata needed for the new experiment."""
    metadata = json.loads((source / ("runs.json" if spatial else "selection.json")).read_text())
    runs = metadata["trials" if spatial else "runs"]
    for name in ("crop-jepa", "crop-bc") if spatial else OLD:
        for row in runs[name]:
            seed = row["args"]["seed"] if spatial else row["seed"]
            expected = metadata["hashes"][name][seed - 61] if spatial else row["actor_sha256"]
            src = source / f"{name}-{seed}.npz"
            if report.digest(src) != expected:
                raise ValueError(f"Unverified policy {src}")
            arm = "hybrid" if name == "crop-jepa" else "bc"
            dest = (
                out / "osjg" / "crop" / f"{arm}-{seed}.npz"
                if spatial
                else report.weights(out, name, seed)
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(src.read_bytes())
            if report.digest(dest) != expected:
                print("Using existing custom policy", dest)
                continue
            meta = dest.with_suffix(".json")
            if not meta.exists():
                meta.write_text(json.dumps({k: row[k] for k in ("args", "history")}) + "\n")
            checkpoint = dest.with_suffix(".model.npz")
            if name.endswith("wing") or checkpoint.exists():
                continue
            with np.load(src) as d:
                net = {k: d[k] for k in d.files if not k.startswith("check_")}
            if name in ("jepa-extra", "crop-jepa"):
                with np.load(source / f"{name}-{seed}-predictor.npz") as model:
                    net.update(dict(model))
            else:
                # With zero auxiliary weight the BC predictor is never optimized.
                a, b = jax.random.split(jax.random.key(seed))
                net["forward.in"] = np.asarray(jax.random.normal(a, (68, 128)) * 0.12)
                net["forward.out"] = np.asarray(jax.random.normal(b, (128, 64)) * 0.01)
            np.savez_compressed(checkpoint, **net)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path)
    p.add_argument("--spatial", action="store_true")
    p.add_argument("--out", type=Path, default=Path("outputs"))
    opts = p.parse_args()
    restore(
        opts.source or (Path("flight/results/spatial") if opts.spatial else report.ROOT),
        opts.out,
        spatial=opts.spatial,
    )
