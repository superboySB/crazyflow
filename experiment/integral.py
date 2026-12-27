"""Select a single integral gain with the deployed controller held fixed."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

GAINS = (0.0, 0.45, 0.85, 1.25, 1.8)
MASSES = (0.8, 1.4, 2.0)


def configs(src, dst):
    model = json.loads(src.read_text())
    dst.mkdir(parents=True, exist_ok=True)
    for i, gain in enumerate(GAINS):
        (dst / f"tune-{i}.json").write_text(
            json.dumps(dict(**model, integral_gain=gain), indent=2) + "\n"
        )


def record(folder, seed, mass, n, goals):
    meta = json.loads((folder / "summary.json").read_text())
    assert meta["seed"] == meta["reset_seed"] == seed and meta["mass"] == mass
    np.testing.assert_allclose(meta["mass_range"], [mass, mass], atol=1e-5)
    assert meta["envs"] == n and meta["steps"] == 2000
    with np.load(folder / "trials.npz", allow_pickle=False) as f:
        target = f["goal"]
        if goals:
            np.testing.assert_allclose(target, goals[0], atol=1e-6)
        else:
            goals.append(target)
        pos, angle = f["final_m"], f["final_rad"]
        alive = f["alive"]
        good = alive & (pos < 0.3) & (angle < 0.4)
        np.testing.assert_array_equal(good, f["success"])
        strict = alive & (pos < 0.1) & (angle < 0.2)
        return dict(
            seed=seed,
            mass=mass,
            n=n,
            alive=int(alive.sum()),
            success=int(good.sum()),
            strict=int(strict.sum()),
            reward=round(float(f["score"].mean()), 5),
            median_mm=round(1000 * float(np.median(pos)), 3),
            p90_mm=round(1000 * float(np.percentile(pos, 90)), 3),
            median_rad=round(float(np.median(angle)), 6),
        )


def save(rows, file):
    file.parent.mkdir(exist_ok=True, parents=True)
    with file.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def select(src):
    goals = []
    results = []
    for i, gain in enumerate(GAINS):
        row = record(src / f"tune-{i}", 70773, 1.4, 256, goals)
        results.append(dict(gain=gain, **row))
    i = max(
        range(len(GAINS)),
        key=lambda j: (results[j]["strict"], results[j]["success"], results[j]["reward"]),
    )
    shutil.copyfile(src / f"tune-{i}.json", src / "trimmed.json")
    save(results, src / "gains.csv")
    print(results[i])


def evaluate(src, out):
    goals = []
    results = []
    for mass in MASSES:
        for label in ("plain", "trimmed"):
            results.append(
                dict(model=label, **record(src / f"extra-{label}-{mass}", 60419, mass, 1024, goals))
            )
    save(results, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("configs", "select", "evaluate"))
    p.add_argument("--model", type=Path, default=Path("release/models/design4096/best.json"))
    p.add_argument("--root", type=Path, default=Path("outputs/runs"))
    p.add_argument("--out", type=Path, default=Path("outputs/integral.csv"))
    args = p.parse_args()
    if args.stage == "configs":
        configs(args.model, args.root)
    elif args.stage == "select":
        select(args.root)
    else:
        evaluate(args.root, args.out)
