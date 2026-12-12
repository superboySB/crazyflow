"""Score deployments on the fixed validation frames and state draws of a training recipe."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import yaml

from . import model, train
from .collect import read_shard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/yopo-data"))
    parser.add_argument("--config", type=Path, default=Path("config/yopo.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/yopo-validation.json"))
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    meta = json.loads((args.data / "collection.json").read_text())
    record = dict(collection=meta, config=cfg, results=[])
    indices = None
    if "epochs" in cfg:
        _, indices = train.epoch_split(meta["maps"], meta["frames"], cfg["batch_size"])
        _, batch = train.dataset(args.data)
        record["held_out_per_map"] = meta["frames"] // 10
    else:
        held_out = meta["maps"] - 1
        shard = read_shard(args.data / f"forest-{held_out:03d}.npz", meta["frames"])
        batch = jax.device_put(tuple(x[None] for x in shard))
        record["held_out_seed"] = meta["seed"] + held_out
    _, validate = train.loops(cfg, None, selection_metrics=True)
    for path in args.models:
        metrics = {k: float(v) for k, v in validate(*model.load(path), batch, indices).items()}
        selection = {
            key: metrics.pop(key)
            for key in (
                "selected_cost",
                "selected_safety",
                "cost_above_minimum",
                "minimum_cost_match",
            )
        }
        print(path.name, metrics, selection)
        record["results"].append(
            dict(
                file=path.name,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                metrics=metrics,
                selection=selection,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
