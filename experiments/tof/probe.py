"""Re-fit linear probes on all usable training windows, using saved actors only."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from data import TEACHERS, encode
from report import EVAL, write_csv
from train import windows

from crazyflow.tof.policy import load_policy


@jax.jit
def features(layers, x):
    return encode(layers, x)


def full_score(layers, x, y, test, truth):
    h = np.asarray(features(layers, x), dtype=np.float64)
    z = np.asarray(features(layers, test), dtype=np.float64)
    h_mean = h.mean(0)
    h -= h_mean
    y = y.astype(np.float64)
    y_mean = y.mean(0)
    gram = h.T @ h / len(x)
    coef = np.linalg.solve(gram + 1.0e-4 * np.eye(h.shape[1]), h.T @ (y - y_mean) / len(x))
    residual = (z - h_mean) @ coef + y_mean - truth
    r2 = 1 - np.mean(residual**2, axis=0) / truth.astype(np.float64).var(axis=0)
    return dict(
        velocity_r2=float(r2[:3].mean()), clearance_r2=float(r2[3]), distance_r2=float(r2[4])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=list(EVAL), default=list(EVAL))
    args = parser.parse_args()
    rows = []
    for teacher in TEACHERS:
        test, truth, _ = windows(args.root / "teacher" / f"{teacher}-probe.npz", 4)
        test = jnp.asarray(test["x"])
        for small in (False, True):
            data, y, _ = windows(
                args.root / "teacher" / f"{teacher}-train.npz", 4, worlds=32 if small else None
            )
            x = jnp.asarray(data["x"])
            for group in args.groups:
                if (group == "small") != small:
                    continue
                args_file = args.root / group / "args.json"
                if teacher not in json.loads(args_file.read_text())["teachers"]:
                    continue
                paths = sorted((args.root / group).glob(f"{teacher}-*.npz"))
                if not paths:
                    raise FileNotFoundError(group)
                for path in paths:
                    meta, params = load_policy(path)
                    assert meta["horizon"] == 4 and meta["train_samples"] == len(x)
                    metrics = full_score(params["actor"][:-1], x, y, test, truth)
                    rows.append(
                        dict(group=group, teacher=teacher, model=path.stem, n=len(x), **metrics)
                    )
    write_csv(args.output, rows)
    print("Scored", len(rows), "actors")


if __name__ == "__main__":
    main()
