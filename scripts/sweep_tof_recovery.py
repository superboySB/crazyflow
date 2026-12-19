"""Calibrate handedness continuity on inner training rooms, before evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scale_nav.navmesh import NavMesh
from scripts.probe_tof_rooms import policy, rollout_room
from scripts.tof_holdout import make_pairs
from scripts.tof_raycast import Rooms


def generate(args, subset, seed):
    names = json.loads((args.rooms / "manifest.json").read_text())[subset]
    arr = []
    for i, name in enumerate(names):
        mesh = NavMesh(args.meshes / f"{name}.navmesh")
        arr.append(make_pairs(mesh.area, mesh.floor_y, seed + i, args.pairs))
    rooms = Rooms(args.rooms, names)
    rooms.endpoints = torch.as_tensor(np.concatenate(arr), device=rooms.device)
    rooms.goal_ids = torch.arange(len(names), device=rooms.device).repeat_interleave(args.pairs * 2)
    return rooms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rooms", "meshes", "checkpoint", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=128)
    args = p.parse_args()
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    manifest = json.loads((args.rooms / "manifest.json").read_text())
    if (
        manifest["dev"] != ckpt["config"]["dev"]["names"]
        or set(manifest["train"]) & set(manifest["dev"])
        or "risk" not in ckpt
    ):
        raise ValueError("Need calibrated policy and original development split")
    model = policy(args.checkpoint, "cuda")
    rooms = generate(args, "dev", 20310116)
    choices = []
    for consistency in (0.0, 0.5, 1.0, 2.0, 4.0):
        for rotation in (1.0, 0.5, 0.0):
            for back in (0.0, 1.0):
                model.recovery = (consistency, rotation, back)
                result = rollout_room(rooms, model, 1, 3141)
                m = result["all"]
                # Require no more than a 1% absolute collision increase vs baseline.
                if not choices:
                    ceiling = m["collision"] + 0.01 * m["n"]
                score = (m["reached"] - 0.5 * m["timeout"] - 0.6 * m["collision"]) / m["n"]
                rec = {
                    "recovery": model.recovery,
                    "result": result,
                    "score": score,
                    "eligible": m["collision"] <= ceiling,
                }
                print(model.recovery, m, round(score, 5), rec["eligible"], flush=True)
                choices.append(rec)
    best = max((r for r in choices if r["eligible"]), key=lambda r: r["score"])
    ckpt["recovery"] = best["recovery"]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.output / "best.pt")
    (args.output / "recovery.json").write_text(
        json.dumps({"selected": best, "choices": choices}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
