"""Replay a stored observation or supply a sensor packet for the causal four-command policy."""

import argparse
from pathlib import Path

import numpy as np
from policy import action, load

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("weights", type=Path)
parser.add_argument("--packet", type=Path, help="NPY with a single environment observation")
args = parser.parse_args()
p = load(args.weights)
if args.packet:
    x = np.load(args.packet, allow_pickle=False)
    if x.shape == (344,):
        from tof import normalize, teacher

        task = args.weights.parent.name
        if task not in ("ppo", "appo"):
            parser.error("ToF weights must be in a ppo or appo folder")
        x = normalize(teacher(task), x)
    elif x.shape != (65,):
        parser.error("Expected 65 (balloon) or 344 (ToF) observation channels")
    q = action(p, x)
else:
    with np.load(args.weights) as f:
        q = action(p, f["x"])[0]
        print("max |Δu| vs stored GPU batch:", np.abs(np.asarray(q) - f["u"][0]).max())
print("normalized roll, pitch, yaw or yaw rate, thrust:", np.asarray(q))
