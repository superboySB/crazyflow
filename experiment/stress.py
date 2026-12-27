"""Package paired, held-out load extrapolation scores. No model selection is performed."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = (
    "geometric",
    "design2048",
    "design2048-s17",
    "design2048-s89",
    "design4096",
    "design4096-s17",
    "design4096-s89",
)
MASSES = (0.8, 1.4, 2.0)
SEED = 17926
FIELDS = ("alive", "final_m", "final_rad", "score", "length", "success")


def pack(source, path):
    targets = None
    collected = {"seed": np.array(SEED)}
    for model in MODELS:
        for mass in MASSES:
            name = f"{model}-{mass}"
            folder = source / ("sweep-" + name)
            meta = json.loads((folder / "summary.json").read_text())
            assert meta["reset_seed"] == meta["seed"] == SEED
            assert meta["mass"] == mass and meta["envs"] == 1024 and meta["steps"] == 2000
            np.testing.assert_allclose(meta["mass_range"], [mass, mass], atol=1e-5)
            with np.load(folder / "trials.npz", allow_pickle=False) as trial:
                if targets is None:
                    targets = trial["goal"]
                np.testing.assert_allclose(targets, trial["goal"], atol=1e-6)
                np.testing.assert_allclose(trial["score"].mean(), meta["reward"], rtol=1e-6)
                for key in FIELDS:
                    collected[f"{name}_{key}"] = trial[key]
                collected[name + "_mass_range"] = np.array(meta["mass_range"])
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, goal=targets, **collected)


def results(path):
    with np.load(path, allow_pickle=False) as data:
        assert data["goal"].shape == (1024, 7)
        assert int(data["seed"]) == SEED
        for model in MODELS:
            for mass in MASSES:
                name = f"{model}-{mass}"
                np.testing.assert_allclose(data[name + "_mass_range"], [mass, mass], atol=1e-5)
                alive, pos, angle, score, length, success = [data[f"{name}_{k}"] for k in FIELDS]
                np.testing.assert_array_equal(success, alive & (pos < 0.3) & (angle < 0.4))
                assert len(alive) == 1024 and np.all(length[alive] >= 1999)
                yield dict(
                    policy=model,
                    mass=mass,
                    envs=len(alive),
                    alive=alive.sum(),
                    success=success.sum(),
                    strict=(alive & (pos < 0.1) & (angle < 0.2)).sum(),
                    reward=round(float(score.mean()), 4),
                    median_m=round(float(np.median(pos)), 5),
                    median_rad=round(float(np.median(angle)), 5),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, help="Read sweep-* runs and write a local scores archive.")
    p.add_argument("--archive", type=Path, default=Path("release/stress.npz"))
    p.add_argument("--out", type=Path, default=Path("outputs/stress.csv"))
    args = p.parse_args()
    if args.pack:
        pack(args.pack, args.archive)
    output = list(results(args.archive))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(output)
