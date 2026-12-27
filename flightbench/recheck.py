"""Replay every saved policy on its original fixed validation sample."""

import argparse
from pathlib import Path

import jax
import numpy as np

from . import env, maps, net, plant, report, train


def replay(mode, model, n):
    @jax.jit
    def validate(bank, actor):
        return train.validate(bank, model, actor, mode, n)

    return validate


def main(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", default=maps.DEFAULT)
    p.add_argument("--root", type=Path, default=Path("release"))
    p.add_argument("--out", type=Path, default=Path("outputs/recheck.json"))
    p.add_argument("--policies", nargs="+", default=[*report.PPO, *report.IL])
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 29, 47])
    args = p.parse_args(argv)
    bank = env.load(args.maps)
    partial = train.transfer_bank(bank)
    functions = {}
    base = plant.tables()
    model = plant.setup(base)
    results = {}
    data = dict(jax=jax.__version__, device=jax.devices()[0].device_kind, results=results)
    for name in args.policies:
        for seed in args.seeds:
            path = args.root / name / str(seed)
            config = report.load(path / "config.json")
            selection = report.load(path / "selection.json")
            n = config["validation_size"]
            if config["validation_key"] != train.VAL_KEY:
                p.error("Expected original validation key")
            for variant in ("best", "bc") if name in report.IL else ("best",):
                actor, mode, tables, step = net.load(path / (variant + ".npz"))
                ref = selection[variant]
                if tables != base or step != ref["step"]:
                    p.error(f"Calibration or step mismatch in {path}")
                samples = partial if name == "transfer" else bank
                if (mode, n) not in functions:
                    functions[mode, n] = replay(mode, model, n)
                current = jax.device_get(functions[mode, n](samples, actor))
                tag = f"{name}_{seed}_{variant}"
                row = dict(
                    step=step,
                    samples=n,
                    stored=ref["quality"],
                    quality=float(current["quality"]),
                    stored_successes=round(ref["success"] * n),
                    successes=round(float(current["success"]) * n),
                    cases=current["case_rates"].tolist(),
                )
                row["quality_delta"] = row["quality"] - row["stored"]
                if not np.isfinite(row["quality_delta"]):
                    raise ArithmeticError(tag)
                results[tag] = row
                print(
                    tag,
                    step,
                    row["stored_successes"],
                    row["successes"],
                    row["quality_delta"],
                    flush=True,
                )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    train.write(args.out, data)
