"""Select inference settings with disjoint calibration and confirmation routes in development rooms."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from scale_nav.tof_guard import FORMAT, GuardNet
from scripts.probe_tof_rooms import rollout_room
from scripts.sweep_tof_recovery import generate


def score(row):
    success, collision, _, efficiency = row
    return success - 0.6 * collision + 0.12 * efficiency


def sweep(rooms, net, choices, seed):
    rows = []
    for i in range(0, len(choices), 16):
        group = choices[i : i + 16]
        if len(group) == 1:
            group = group * 2
        net.settings = torch.tensor(group, device="cuda", dtype=torch.float32)
        metrics = rollout_room(rooms, net, 1, seed, groups=len(group))
        rows.extend(
            {"settings": choice, "rates": result, "score": score(result)}
            for choice, result in zip(group, metrics, strict=True)
        )
        top = max(rows, key=lambda r: r["score"])
        print(len(rows), top["settings"], np.round(top["rates"], 4), flush=True)
    return rows[: len(choices)]


def run(args):
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    manifest = json.loads((args.rooms / "manifest.json").read_text())
    if manifest["dev"] != state["config"]["dev"]["names"] or set(manifest["dev"]) & set(
        manifest["train"]
    ):
        raise ValueError("Inconsistent development set")
    net = GuardNet().to("cuda").eval()
    net.load_state_dict(state["model"])
    baseline = (0.0, state.get("risk", 8.0), 4.0, 1.0, 0.0, 0.0, 0.0)
    choices = list(
        itertools.product(
            [0.5],
            [8.0, 16.0, 32.0, 64.0],
            [2.0, 5.0, 10.0],
            [0.0, 1.5],
            [0.0, 0.25],
            [0.0, 2.0],
            [0.0, 1.0],
        )
    )
    rooms = generate(args, "dev", 20310827)
    rows = sweep(rooms, net, [baseline] + choices, 815)
    ranked = sorted(rows, key=lambda r: r["score"], reverse=True)
    top = [r["settings"] for r in ranked[:8]]
    # Check sensitivity to mirroring on a fresh set of routes.
    second = [baseline] + top + [(0.0, *row[1:]) for row in top]
    del rooms
    args.pairs *= 3
    verify = generate(args, "dev", 20311002)
    confirmation = sweep(verify, net, second, 1211)
    best = max(confirmation, key=lambda r: r["score"])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    (output / "sweep.json").write_text(
        json.dumps(
            {"selected": best, "confirmation": confirmation, "calibration": rows},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    state.update(format=FORMAT, settings=best["settings"])
    torch.save(state, output / "best.pt")
    print("selected", best, "baseline", confirmation[0], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rooms", "meshes", "checkpoint", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=64)
    run(p.parse_args())
