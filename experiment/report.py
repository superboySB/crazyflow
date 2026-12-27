"""Recompute the held-out camera sequence benchmark. The simulator separately measures lock success."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

from .filter import load, update
from .train import batch


def score(w, samples, mode):
    obs, truth, h, dt = samples

    def step(carry, sample):
        z, height, delay, i = sample
        pred, scale = update(j, w, *carry, z, height, delay, i)
        if mode == "constant":
            pred = carry[0] + 0.35 * (z - carry[0])
        if mode == "last":
            pred = z
        return (pred, scale), pred

    _, pred = jax.lax.scan(
        step, (obs[0], j.full_like(obs[0], 0.02)), (obs[1:], h[1:], dt[1:], j.arange(1, len(obs)))
    )
    dist = j.linalg.norm(pred[..., :2] - truth[1:, :, :2], axis=-1) * 1000.0
    return j.array([dist.mean(), dist[-6:].mean(), j.quantile(dist[-6:].mean(axis=0), 0.95)])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, default=Path("release"))
    cli.add_argument("--out", type=Path, default=Path("outputs/report"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    weights = sorted(args.root.glob("fit-*/gain.npz"))
    assert weights
    names = [p.parent.name for p in weights]
    fields = [
        "name",
        "envs",
        "updates",
        "seed",
        "device",
        "seconds",
        "valid_step",
        "valid_score",
        "nominal",
        "nominal_late",
        "nominal_p95",
        "augmented",
        "augmented_late",
        "augmented_p95",
    ]
    rows = []
    for p in weights:
        config = json.loads(p.with_name("config.json").read_text())
        best = json.loads(p.with_name("best.json").read_text())
        last = json.loads(p.with_name("scores.jsonl").read_text().splitlines()[-1])
        assert last["step"] == config["steps"]
        rows.append(
            [
                p.parent.name,
                config["envs"],
                config["steps"],
                config["seed"],
                config["device"],
                last["seconds"],
                best["step"],
                best["score"],
            ]
        )
    i = min(range(len(rows)), key=lambda k: rows[k][-1])
    print("Selected from validation:", names[i])
    shutil.copyfile(weights[i], args.out / "selected.npz")
    (args.out / "selected.txt").write_text(names[i] + "\n")
    for baseline in ("constant", "last"):
        rows.append([baseline] + [""] * 7)
    evaluate = jax.jit(score, static_argnums=(2,))
    for aug in (False, True):
        samples = batch(jax.random.key(827931), 16384, aug)
        for p, row in zip(weights + [weights[0], weights[0]], rows, strict=True):
            mode = "learn" if row[0] in names else row[0]
            metrics = np.asarray(evaluate(load(p), samples, mode))
            assert np.isfinite(metrics).all()
            row.extend(metrics.tolist())
    with (args.out / "holdout.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)
    for row in rows:
        print(row[0], *(round(x, 3) for x in row[-6:]))


if __name__ == "__main__":
    main()
