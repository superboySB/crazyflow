"""Verify paired targets, count first episodes only and summarize holdout trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def rows(root):
    target = None
    for name in (
        "orig",
        "fast",
        "wide",
        "geometric",
        "design2048",
        "design4096",
        "design2048-s17",
        "design4096-s17",
        "design2048-s89",
        "design4096-s89",
    ):
        masses = (1.4,) if name == "orig" else (1.4, 1.2, 1.6)
        for mass in masses:
            folder = root / f"{name}-{mass}"
            cfg = json.loads((folder / "summary.json").read_text())
            if any(
                cfg[k] != v
                for k, v in dict(
                    mass=mass, seed=86214, reset_seed=86214, steps=2000, envs=1024
                ).items()
            ):
                raise ValueError((folder, cfg))
            np.testing.assert_allclose(cfg["mass_range"], [mass, mass], rtol=1e-5)
            with np.load(folder / "trials.npz", allow_pickle=False) as f:
                if target is None:
                    target = f["goal"]
                np.testing.assert_allclose(f["goal"], target, atol=1e-6)
                pos = f["final_m"]
                angle = f["final_rad"]
                alive = f["alive"]
                ok = alive & (pos < 0.3) & (angle < 0.4)
                np.testing.assert_array_equal(ok, f["success"])
                assert len(alive) == 1024
                assert (f["length"][alive] >= 1999).all()
                np.testing.assert_allclose(f["score"].mean(), cfg["reward"], rtol=1e-6)
                yield dict(
                    policy=name,
                    mass=mass,
                    envs=len(ok),
                    alive=alive.sum(),
                    success=ok.sum(),
                    strict=(alive & (pos < 0.1) & (angle < 0.2)).sum(),
                    reward=round(float(f["score"].mean()), 4),
                    median_m=round(float(np.median(pos)), 5),
                    median_rad=round(float(np.median(angle)), 5),
                    p90_m=round(float(np.percentile(pos, 90)), 5),
                    p90_rad=round(float(np.percentile(angle, 90)), 5),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("release/trials"))
    p.add_argument("--out", type=Path, default=Path("outputs/summary.csv"))
    a = p.parse_args()
    data = list(rows(a.root))
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    for r in data:
        print(*r.values())


if __name__ == "__main__":
    main()
