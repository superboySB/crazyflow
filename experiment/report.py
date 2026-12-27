"""Report hidden force prediction errors. This test is separate from object success in MuJoCo."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from .observer import advance, load
from .train import batch


def calc(w, x, mode):
    measured, gt = x

    def step(state, z):
        out, v = advance(j, w, *state, z)
        if mode == "fixed":
            out = state[0] + 0.35 * j.clip(z - state[0], -1.0, 1.0)
        if mode == "last":
            out = z
        if mode == "none":
            out = 0.0 * z
        return (out, v), out

    x0 = j.zeros_like(gt[0])
    _, est = jax.lax.scan(step, (x0, x0), measured[:-1])
    difference = est[40:] - gt[41:]
    return j.array(
        [
            j.abs(difference).mean(),
            j.sqrt((difference**2).mean()),
            j.quantile(j.abs(difference).mean(axis=0), 0.95),
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("release"))
    parser.add_argument("--out", type=Path, default=Path("outputs/report"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = sorted(args.root.glob("fit-*/observer.npz"))
    rows = []
    for path in models:
        config = json.loads(path.with_name("config.json").read_text())
        end = json.loads(path.with_name("scores.jsonl").read_text().splitlines()[-1])
        best = json.loads(path.with_name("best.json").read_text())
        assert end["step"] == config["steps"]
        rows.append(
            [
                path.parent.name,
                config["envs"],
                config["steps"],
                config["seed"],
                config["device"],
                end["seconds"],
                best["step"],
                best["score"],
            ]
        )
    selected = models[min(range(len(rows)), key=lambda i: rows[i][-1])]
    print("Selected by validation", selected)
    shutil.copyfile(selected, args.out / "selected.npz")
    (args.out / "selected.txt").write_text(selected.parent.name + "\n")
    for name in ("none", "last", "fixed"):
        rows.append([name] + [""] * 7)
    test = jax.jit(calc, static_argnums=(2,))
    for augment in (False, True):
        samples = batch(jax.random.key(540283), 16384, augment)
        for row, path in zip(rows, models + [selected] * 3, strict=True):
            scores = np.array(
                test(load(path), samples, "learn" if row[0].startswith("fit-") else row[0])
            )
            assert np.isfinite(scores).all()
            row.extend(scores.tolist())
    with (args.out / "holdout.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "name",
                "envs",
                "updates",
                "seed",
                "device",
                "seconds",
                "valid_step",
                "valid_score",
                "nominal_mae",
                "nominal_rmse",
                "nominal_p95",
                "augmented_mae",
                "augmented_rmse",
                "augmented_p95",
            ]
        )
        writer.writerows(rows)
    for row in rows:
        print(row[0], *(round(x, 5) for x in row[-6:]))


if __name__ == "__main__":
    main()
