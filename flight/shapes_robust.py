"""Additional paired dynamics, crossing and end-of-flight checks for model comparison."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import jax
import numpy as np

from . import actor, cem, shapes, sim


def main() -> None:
    """Re-fly the same held-out task at nominal and increased disturbance magnitudes."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("bc", "cem", "proposal", "gap"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument(
        "--splits",
        nargs="+",
        choices=("orig", "test", "heldout", "stress", "sealed"),
        default=["orig", "heldout", "stress"],
    )
    p.add_argument("weights", type=Path, nargs="+")
    args = p.parse_args()
    batch = 256
    args.out.mkdir(parents=True, exist_ok=True)
    mode = "cem" if args.mode == "proposal" else args.mode
    run = jax.jit(partial(shapes.fly, size=batch, mode=mode, telemetry=True))
    if args.mode == "gap":
        from gap_jepa import actor as online
    else:
        online = cem if mode == "cem" else actor
    weights = []
    for model in args.weights:
        selection = model.with_suffix(".json")
        if mode == "gap" and selection.is_file():
            record = json.loads(selection.read_text())
            if record["history"][-1]["step"] != record["args"]["steps"]:
                raise ValueError(f"Incomplete validation sweep: {selection}")
        digest = hashlib.sha256(model.read_bytes()).hexdigest()
        params = cem.load(model, -1.0) if args.mode == "proposal" else online.load(model)
        weights.append((params, model, digest))
    for split in args.splits:
        path = {
            "orig": Path("trajectory/data/test.npz"),
            "stress": args.root / "osjg/stress.npz",
            "sealed": args.root / "osjg/sealed.npz",
        }.get(split, args.root / f"shapes/{split}.npz")
        sim_seed = 2403 if split == "sealed" else 403
        with np.load(path) as f:
            ids = f["sample_id"]
        if len(ids) != 2048:
            raise ValueError("Incomplete paired set")
        plans = sim.load_plans(path, len(ids))
        for key in ("vel", "pos", "quat_xyzw", "thrust"):
            # Drop all but the initial indices from simulation input.
            plans[key] = plans[key][:, :1]
        for domain in (0.25, 1.0):
            for params, model, digest in weights:
                rows = []
                for i in range(0, len(ids), batch):
                    key = jax.random.fold_in(jax.random.key(sim_seed), i)
                    chunk = jax.tree.map(lambda x: x[i : i + batch], plans)
                    rows.append(jax.device_get(run(params, key, chunk, domain=domain)))
                data = jax.tree.map(lambda *x: np.concatenate(x), *rows)
                out = args.out / f"{model.stem}-{split}-{domain}.npz"
                if hashlib.sha256(model.read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f"Model changed during rollout: {model}")
                np.savez_compressed(
                    out,
                    **data,
                    sample_id=ids,
                    seed=sim_seed,
                    domain=domain,
                    split=split,
                    model_sha=digest,
                )
                print(out, int(data["success"].sum()), int(data["valid"].sum()), flush=True)


if __name__ == "__main__":
    main()
