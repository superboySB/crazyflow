"""Verify single-action equivalence with the official INTACT Direct forward pass."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np
from direct import command, read


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("references", type=Path)
    args = ap.parse_args()
    run = jax.jit(command)
    results = {}
    for p in sorted(args.references.glob("*.npz")):
        weights = read(args.folder / p.name)
        with np.load(p) as data:
            row = {}
            for mode, tag in [(2, "deploy"), (1, "zero")]:
                u = np.asarray(run(weights, data["x"], data["prev"], mode))
                row[tag + "_max_abs"] = float(np.abs(u - data[tag]).max())
                np.testing.assert_allclose(u, data[tag], atol=2e-5, rtol=1e-5)
            for tag in ("deploy", "zero", "future"):
                row[tag + "_mse"] = float(
                    ((np.clip(data[tag], -1.0, 1.0) - data["target"]) ** 2).mean()
                )
        results[p.stem] = row
    assert len(results) > 0
    print(json.dumps(results, indent=2, allow_nan=False))
    (args.references / "parity.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
