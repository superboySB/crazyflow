"""Evaluate one-step latent lookahead with calibration confined to inner development scenes."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from scripts.probe_tof_rooms import policy, rollout_room
from scripts.sweep_tof_recovery import generate
from scripts.tune_tof_guard import score


def run(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    rooms = generate(args, "dev", 20340712)
    if ckpt["config"]["supervised"] or ckpt["config"]["dev"]["names"] != rooms.names:
        raise ValueError("Expected a transition policy with the original development scenes")
    net = policy(args.checkpoint, "cuda")
    settings = net.settings
    trials = []
    candidates = list(itertools.product((0.5, 1.0, 1.5), (0.0, 16.0, 48.0, 96.0), (0.0, 4.0, 12.0)))
    for i in range(0, len(candidates), 6):
        group = candidates[i : i + 6]
        values = torch.tensor(group, device="cuda", dtype=torch.float32)
        net.settings = settings.repeat(len(group), 1)
        net.settings[:, 1] *= values[:, 0]
        net.horizon = values[:, 1:]
        results = rollout_room(rooms, net, 1, 75, groups=len(group))
        for choice, res in zip(group, results, strict=True):
            trials.append({"choice": choice, "rates": res, "score": score(res)})
        print(i, max(trials, key=lambda x: x["score"]), flush=True)
    best = max(trials, key=lambda x: x["score"])
    ckpt["settings"] = list(ckpt["settings"])
    ckpt["settings"][1] *= best["choice"][0]
    args.output.mkdir(parents=True, exist_ok=True)
    ablation = args.output.with_name(args.output.name + "-static")
    ablation.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ablation / "best.pt")
    ckpt["horizon"] = best["choice"][1:]
    torch.save(ckpt, args.output / "best.pt")
    (args.output / "horizon.json").write_text(
        json.dumps({"selected": best, "trials": trials}, indent=2, allow_nan=False) + "\n"
    )
    print("done", best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rooms", "meshes", "checkpoint", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=96)
    run(p.parse_args())
