"""Tune short detours using fresh development-room routes only."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from scripts.probe_tof_rooms import policy, rollout_room
from scripts.sweep_tof_recovery import generate


def sweep(net, rooms, choices, seed):
    rows = []
    for i in range(0, len(choices), 6):
        group = choices[i : i + 6]
        if len(group) == 1:
            group = group * 2
        net.bypass = torch.tensor(group, device="cuda", dtype=torch.float32)
        metrics = rollout_room(rooms, net, 1, seed, groups=len(group))
        for key, res in zip(group, metrics, strict=True):
            r, c, t, e = res
            rows.append({"settings": key, "rates": res, "score": r - 0.6 * c - 0.6 * t + 0.15 * e})
        print(i, max(rows, key=lambda r: r["score"]), flush=True)
    return rows[: len(choices)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rooms", "meshes", "checkpoint", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=64)
    args = p.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    rooms = generate(args, "dev", 20370402)
    if rooms.names != state["config"]["dev"]["names"]:
        raise ValueError("Use the training development rooms only")
    net = policy(args.checkpoint, "cuda")
    baseline = (0.0, 1.0, 0.0, 1.0)
    choices = list(
        itertools.product((0.0, 0.45, 0.9, 1.35), (1.0, 0.5, 0.2), (0.0, 5.0), (0.0, 1.0))
    )
    trial = sweep(net, rooms, choices, 9341)
    best = [r["settings"] for r in sorted(trial, key=lambda r: -r["score"])[:11]]
    del rooms
    args.pairs = 128
    confirmation = sweep(net, generate(args, "dev", 20370514), [baseline] + best, 9352)
    limit = confirmation[0]["rates"][1] + 0.015
    selected = max((r for r in confirmation if r["rates"][1] <= limit), key=lambda r: r["score"])
    state["bypass"] = selected["settings"]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.output / "best.pt")
    stats = {"selected": selected, "verification": confirmation, "development": trial}
    (args.output / "bypass.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    print("selected", selected, confirmation[0], flush=True)


if __name__ == "__main__":
    main()
