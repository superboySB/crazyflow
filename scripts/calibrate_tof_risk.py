"""Use held-out synthetic and training-room rollouts to calibrate learned hazard ranking."""

import argparse
import json
from pathlib import Path

import torch

from scale_nav.tof_transition import FORMAT, ToFTransitionNet
from scripts.probe_tof_rooms import rollout_room
from scripts.tof_raycast import Rooms
from scripts.train_tof_foundation import rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rooms", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if ckpt["format"] != FORMAT:
        raise ValueError("Expected transition checkpoint")
    room_names = json.loads((args.rooms / "manifest.json").read_text())["dev"]
    if room_names != ckpt["config"]["dev"]["names"]:
        raise ValueError("Development split changed")
    args.output.mkdir(parents=True, exist_ok=True)
    rooms = Rooms(args.rooms, room_names)
    model = ToFTransitionNet().to("cuda").eval()
    model.load_state_dict(ckpt["model"])
    trials = []
    for k in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0):
        model.risk = k
        dev = rollout_room(rooms, model)
        synth = rollout(model.command, 8192, "cuda", 239001)
        row = {
            "weight": k,
            "rooms": dev,
            "synthetic": synth,
            "score": 0.6 * dev["score"] + 0.4 * synth["score"],
        }
        trials.append(row)
        print(k, dev["all"], synth["success"], synth["collisions"], row["score"], flush=True)
    ckpt["risk"] = max(trials, key=lambda x: x["score"])["weight"]
    torch.save(ckpt, args.output / "best.pt")
    result = {"weight": ckpt["risk"], "candidates": trials}
    (args.output / "calibration.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
