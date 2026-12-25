"""Check geometric feasibility with privileged knowledge of all cabinets and the goal.

This diagnostic flies at a fixed reference height. It has no camera, language
model or learned stop decision. It writes aggregate counts only and never
supplies actions, trajectories or selected episodes to the learning pipeline.
"""

from __future__ import annotations

import argparse
import json
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from aer.deadline import score
from aer.physics import HOVER, PHYSICS_HZ, Flight
from aer.task import HZ, ORIGIN, SCALE, arrived, attitude, contact

if TYPE_CHECKING:
    from aer.task import Cases

HORIZON = 12 * HZ
HOLD = 10


def _passages(
    scene: np.ndarray, goal: np.ndarray, layout: str
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return each longitudinal slab and the lateral coordinate to track through it."""
    a, b, c = scene[:, 8:13], scene[:, 18:23], scene[:, 23:28]
    door = goal[:, 1]
    if layout == "pillar":
        return [(a, door)]
    if layout in ("islands", "switchback"):
        boxes = (a, b) if layout == "islands" else (a, b, c)
        return [(box, box[:, 1] - np.sign(box[:, 1]) * (box[:, 3] + 0.43)) for box in boxes]
    if layout == "funnel":
        return [(b, np.zeros_like(door))]
    if layout in ("gate", "splitter"):
        # A and B comprise a single opening between the inner faces.
        middle = (a[:, 1] - a[:, 3] + b[:, 1] + b[:, 3]) * 0.5
        return [(a, middle)] if layout == "gate" else [(a, middle), (c, door)]
    raise ValueError(f"Unknown diagnostic layout {layout}")


def reference(scene: np.ndarray, state: np.ndarray, goal: np.ndarray, layout: str) -> np.ndarray:
    """Map privileged geometry and true state to normalized CF21B attitude and thrust."""
    x, y, z, vx, vy, vz, roll, pitch, yaw = state[:, :9].T
    target_y = goal[:, 1]
    forward = np.clip(1.7 * (goal[:, 0] - x), -0.7, 1.45)
    # Consider the far slabs first so the nearest unfinished passage controls
    # lateral motion. Brake toward a slab's entrance until aligned with its lane.
    for box, lane in reversed(_passages(scene, goal, layout)):
        pending = x < box[:, 0] + box[:, 2] + 0.02
        target_y = np.where(pending, lane, target_y)
        brake = np.maximum(1.3 * (box[:, 0] - box[:, 2] - 0.08 - x), 0)
        wait = pending & (np.abs(lane - y) > 0.20)
        forward = np.where(wait, np.minimum(forward, brake), forward)
    lateral = np.clip(2.0 * (target_y - y), -1.45, 1.45)
    ax = np.clip(3.8 * (forward - vx), -2.25, 2.25)
    ay = np.clip(3.8 * (lateral - vy), -2.25, 2.25)
    az = np.clip(6.0 * (1.25 - z) - 4.0 * vz, -1.8, 1.8)
    push = 9.81 + az
    # Resolve world accelerations in the current heading and compensate for
    # the fitted roll and pitch response of Crazyflow's cf21B_500 model.
    gain = 156.34812197843243 / 139.7494294272397
    c, s = np.cos(yaw), np.sin(yaw)
    roll_cmd = np.arctan((s * ax - c * ay) / push) * gain
    pitch_cmd = np.arctan((c * ax + s * ay) / push) * gain
    thrust = HOVER * push / 9.81 / np.maximum(np.cos(roll) * np.cos(pitch), 0.8)
    cmd = np.stack((roll_cmd, pitch_cmd, np.zeros_like(yaw), thrust), axis=1)
    return np.clip((cmd - ORIGIN) / SCALE, -1, 1).astype(np.float32)


def diagnose(flight: Flight, cases: Cases, layout: str) -> dict:
    """Score both deadlines on the same flights, giving a contact priority over arrival."""
    scene, initial, goal, _ = cases
    state = flight.reset(initial)
    n = len(scene)
    outcome = np.full(n, "T")
    length = np.full(n, HORIZON)
    dwell = np.zeros(n, int)
    for tick in range(1, HORIZON + 1):
        active = outcome == "T"
        command = reference(scene, state, goal, layout)
        command[~active] = 0
        state = flight.step(attitude(command))
        hit = contact(scene, flight.trace).any(axis=0)
        dwell = np.where(arrived(state, goal), dwell + 1, 0)
        finish = active & (hit | (dwell >= HOLD))
        length[finish] = tick
        outcome[finish] = np.where(hit, "C", "S")[finish]
    curve = score(outcome, length, HORIZON)
    return dict(layout=layout, n=n, curve=[curve[0], curve[-1]])


def main() -> None:
    """Run the full paired holdout without excluding failed flights."""
    from aer.holdout import LAYOUTS, SEED, sample

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=1024)
    args = parser.parse_args()
    results = []
    initial = sample(args.count, LAYOUTS[0])[1]
    with closing(Flight(initial, hz=HZ)) as flight:
        for layout in LAYOUTS:
            result = diagnose(flight, sample(args.count, layout), layout)
            print(result, flush=True)
            results.append(result)
    report = dict(
        privileged=True,
        learned_stop=False,
        seed=SEED,
        control_hz=HZ,
        contact_hz=PHYSICS_HZ,
        arrival_ticks=HOLD,
        results=results,
    )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
