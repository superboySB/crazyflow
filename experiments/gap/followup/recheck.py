"""Re-evaluate stored weights after a new Docker build or a new XLA compilation."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from . import run
from .audit import interval

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("--weights", type=Path, default=HERE.parent / "native/weights")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    actor = run.teacher()
    pilot = HERE / "evidence/specialist.npz"
    results = {}
    episodes = {}
    for mode in ("weight10", "image03", "image1", "combined10"):
        data = []
        for seed in range(921, 927):
            name = f"seed{seed}-{mode}"
            p, norm = run.load(args.weights / (name + ".npz"))
            out = [run.evaluate(actor, p, norm, jax.random.key(365019 + i)) for i in range(32)]
            flags, _, _, valid = [np.concatenate(v) for v in zip(*out)]
            assert flags.shape == (4096,) and valid.all()
            episodes[name] = flags
            data.append(flags)
        results[mode] = np.stack(data)
    summary = {"counts": {k: int(v.sum()) for k, v in results.items()}}
    for treatment, reference in (("weight10", "image03"), ("combined10", "image1")):
        delta = results[treatment].astype(int) - results[reference]
        summary[treatment + "_vs_" + reference] = dict(
            diff_pp=100 * delta.mean(), ci95=interval(delta).tolist(), by_seed=delta.sum(1).tolist()
        )
    p, norm = run.load(pilot)
    out = [run.evaluate(actor, p, norm, jax.random.key(481144 + i)) for i in range(32)]
    episodes["seed911-weight10"] = np.concatenate([v[0] for v in out])
    summary["seed911"] = int(episodes["seed911-weight10"].sum())
    np.savez_compressed(args.output / "episodes.npz", **episodes)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
