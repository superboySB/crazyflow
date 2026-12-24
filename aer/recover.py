"""Collect additional expert labels along noisy policy rollouts in new training rooms.

Each control is a convex blend of the clipped policy output and expert action.
The controller sees perturbed RGB and onboard measurements. The saved simulator
states remain clean so aer.train can re-render and re-augment them. A collision
discards a whole flight. A timeout still provides useful corrections.
"""

from __future__ import annotations

import argparse
import math
import time
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from aer.physics import Flight
from aer.pilot import _load
from aer.render import render
from aer.stress import Perturbation
from aer.task import STEPS, arrived, attitude, contact, sample, sensors, teacher

if TYPE_CHECKING:
    from aer.model import Model
    from aer.task import Cases


@torch.inference_mode()
def rollout(
    flight: Flight,
    net: Model,
    vectors: torch.Tensor,
    cases: Cases,
    *,
    seed: int,
    level: float,
    beta: float,
) -> dict[str, np.ndarray]:
    """Label current states before stepping, recording the actual preceding command."""
    if not 0 <= beta <= 1:
        raise ValueError("Teacher weight beta must be in [0, 1]")
    scene, initial, goal, instruction = cases
    n = len(scene)
    device = vectors.device
    camera = torch.as_tensor(scene, device=device)
    text = vectors[instruction]
    stress = Perturbation(n, device, seed, level)
    state = flight.reset(initial)
    previous = np.zeros((n, 4), np.float32)
    collision = np.zeros(n, bool)
    trajectory = np.empty((n, STEPS, 21), np.float32)
    for tick in range(STEPS):
        rgb = render(camera, torch.as_tensor(state.copy(), device=device))
        onboard = torch.as_tensor(sensors(state, previous), device=device)
        rgb, onboard = stress(rgb, onboard)
        # Same single-frame path as Pilot. Keep collecting past predicted stops.
        raw, _, _ = net(rgb[:, None], onboard[:, None], text)
        policy = raw[:, 0].clamp(-1, 1)

        # Wide rooms use the high teacher. Two-cabinet rooms dispatch to aer.slalom.
        expert = teacher(scene, state, goal, high=scene.shape[1] == 18)
        row = trajectory[:, tick]
        row[:, :12] = state
        row[:, 12:16] = previous
        row[:, 16:20] = expert
        row[:, 20] = arrived(state, goal)
        action = (1 - beta) * policy.cpu().numpy() + beta * expert
        action[collision] = 0
        state = flight.step(attitude(action))
        collision |= contact(scene, flight.trace).any(0)
        previous = action

    keep = ~collision
    return {"scene": scene[keep], "instruction": instruction[keep], "trajectory": trajectory[keep]}


def generate(
    checkpoint: Path,
    out: Path,
    *,
    text: Path | None = None,
    layout: str = "wide",
    batch: int = 1024,
    batches: int = 4,
    start_index: int = 1000,
    device: str = "cuda",
    level: float = 1.0,
    beta: float = 0.15,
) -> None:
    """Write only train-*.npz shards into a separate empty directory."""
    if layout not in ("wide", "routes") or start_index < 1000:
        raise ValueError("Use wide or routes training rooms with index >= 1000")
    if batches < 1 or batch < 2 or batch % 2:
        raise ValueError("Expected positive batches of paired commands")
    if not 0 <= beta <= 1 or not math.isfinite(level) or level < 0:
        raise ValueError("Expected beta in [0, 1] and a finite nonnegative noise level")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use an empty directory separate from the original data")
    net, step, vectors, _ = _load(checkpoint, text)
    net.deploy().to(device)
    vectors = vectors.to(device)
    print(
        f"Collecting {layout} from {checkpoint} step={step} level={level} beta={beta}", flush=True
    )
    first = sample(batch, "train", start_index, layout=layout)
    total = 0
    with closing(Flight(first[1], device="cpu")) as flight:
        for index in range(start_index, start_index + batches):
            start = time.monotonic()
            cases = first if index == start_index else sample(batch, "train", index, layout=layout)
            data = rollout(flight, net, vectors, cases, seed=73191 + index, level=level, beta=beta)
            n = len(data["scene"])
            if n:
                with (out / f"train-{index}.npz").open("xb") as file:
                    np.savez(file, **data)
            total += n
            stable = data["trajectory"][:, -5:, 20].all(1)
            print(
                f"train-{index} kept={n} collision={batch - n} "
                f"kept_without_final_hover={n - int(stable.sum())} "
                f"elapsed_s={time.monotonic() - start:.2f}",
                flush=True,
            )
    if total == 0:
        raise RuntimeError("No collision-free flights were collected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--text", type=Path, help="Text table for unbundled training weights")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout", choices=("wide", "routes"), default="wide")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=1000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--level", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.15, help="Fixed weight on expert controls")
    generate(**vars(parser.parse_args()))
