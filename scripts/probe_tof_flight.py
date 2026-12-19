"""Does the action-conditioned ToF predictor transfer to actual 125-tick flights?"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scale_nav.tof import ToFSensor
from scale_nav.tof_transition import TransitionPlanner
from scripts.summarize_tof_transition import digest, lines, read


def transitions(row, sensor):
    """Discard the truncated final interval for flights ending in collision."""
    pose = np.array(row["poses"], dtype=float)
    issued = np.array(row["issued_action3"], dtype=np.float32).reshape(-1, 3)
    if len(pose) != len(issued) + 1 or len(issued) != row["steps"]:
        raise ValueError("Incomplete episode")
    if row["termination"] == "collision":
        pose, issued = pose[:-1], issued[:-1]
    if not len(issued):
        return None
    pose[:, 2] += row["floor_y_m"]
    images = np.stack([sensor.sense(p) for p in pose])
    prev = np.zeros_like(issued)
    prev[1:] = issued[:-1]
    return images[:-1], images[1:], issued, prev


@torch.inference_mode()
def score(model, cache, data):
    all_steps = []
    for name in sorted({r["scene"] for r in data}):
        with np.load(cache / f"{name}.npz") as f:
            sensor = ToFSensor.__new__(ToFSensor)
            sensor._origin, sensor._columns, sensor._occupied = (
                f["origin"],
                f["columns"],
                f["occupied"],
            )
        for r in data:
            if r["scene"] == name:
                block = transitions(r, sensor)
                if block is not None:
                    all_steps.append(block)
    obs, nxt, u, prev = (
        torch.from_numpy(np.concatenate(xs)) for xs in zip(*all_steps, strict=True)
    )
    z = model.encode(obs)
    target = model.encode(nxt) - z

    def mse(action):
        return float((model.predict(z, action, prev) - target).square().mean())

    # Keep scene, state and previous command fixed. Only the current action changes.
    rng = torch.Generator(device="cpu").manual_seed(3141)
    shuffle = [mse(u[torch.randperm(len(u), generator=rng)]) for _ in range(16)]
    return {
        "episodes": len(data),
        "steps": len(obs),
        "action": mse(u),
        "previous": mse(prev),
        "shuffled": float(np.mean(shuffle)),
        "copy": float(target.square().mean()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    p.add_argument("--output", type=Path, help="Write the diagnostic outside the original log tree")
    p.add_argument("--checkpoint", type=Path, default=Path("assets/tof/transition.pt"))
    args = p.parse_args()
    rooms = args.root / "rooms"
    names = read(rooms / "manifest.json")["dev"]
    config = torch.load(args.checkpoint, weights_only=True, map_location="cpu")["config"]
    if (
        len(names) != 10
        or config["dev"]["names"] != names
        or set(names) & set(config["train"]["names"])
        or config["supervised"]
    ):
        raise ValueError("Use an action-conditioned checkpoint and its original development rooms")
    net = TransitionPlanner(args.checkpoint).net
    data = {"sha256": digest(args.checkpoint), "scores": {}}
    ids = None
    for label, path in {
        "direct": args.old / "direct",
        "old": args.old / "foundation",
        "escape-bc": args.root / "escape-bc-eval" / "transition",
        "escape-jepa": args.root / "escape-jepa-eval" / "transition",
    }.items():
        if read(path.with_suffix(".json"))["dynamics"] != "crazyflow_cf21b_500":
            raise ValueError("Unexpected dynamics")
        records = [
            r
            for r in lines(path.with_suffix(".jsonl"))
            if r["scene"] in names and r["split"] == "train"
        ]
        current = [r["episode"] for r in records]
        if len(set(current)) != 77 or ids is not None and current != ids:
            raise ValueError("Different demonstration ids")
        ids = current
        result = score(net, rooms, records)
        print(label, result, flush=True)
        data["scores"][label] = result
    output = args.output or args.root / "flight-probe.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
