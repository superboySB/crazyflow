"""Paired door approaches through two staggered, wall-backed cabinets."""

from __future__ import annotations

import numpy as np

from aer.physics import HOVER
from aer.task import ORIGIN, SCALE, Cases

SEEDS = {
    "train": 193507,
    "validation": 193513,
    "test": 193541,
    "shift": 193549,
    "final": 193559,
    "hard": 193573,
    "confirm": 239017,
    "repeat": 241061,
}


def sample(count: int, split: str, index: int = 0) -> Cases:
    """Draw independent rooms in red/blue pairs, keeping prefixes stable across batch sizes."""
    if count < 2 or count % 2:
        raise ValueError("Use an even batch size for paired goals")
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS[split], index]))
    k = count // 2
    # One block per room, independent of how many rooms follow it.
    r = rng.random((k, 36))
    shifted = split in ("shift", "hard", "confirm", "repeat")
    scene = np.empty((k, 23), np.float32)
    scene[:, 0] = 6.10 + 0.55 * r[:, 0] + 0.45 * shifted
    half = scene[:, 1] = 2.80 + 0.56 * r[:, 1]
    scene[:, 3] = 1.07 + 0.41 * r[:, 2]
    scene[:, 4] = -1.07 - 0.41 * r[:, 3]
    scene[:, 5] = 0.96 + 0.25 * r[:, 4]
    scene[:, 7] = r[:, 5] < 0.5
    scene[:, 13:18] = r[:, 6:11]
    # Both inner edges cross the centreline. Each outer face reaches its side wall.
    direction = np.where(r[:, 11] < 0.5, 1, -1)
    scene[:, 8] = 1.38 + 0.30 * r[:, 12]
    scene[:, 18] = scene[:, 8] + 2.02 + 0.31 * r[:, 13]
    for start, side, j in ((8, direction, 14), (18, -direction, 17)):
        edge = 0.10 + 0.22 * r[:, j] + 0.11 * shifted
        scene[:, start + 1] = side * (edge - half) * 0.5
        scene[:, start + 2] = 0.18 + 0.09 * r[:, j + 1]
        scene[:, start + 3] = (half + edge) * 0.5
        scene[:, start + 4] = 2.12 + 0.18 * r[:, j + 2]
    # A lintel remains visible, but the vehicle cannot fit between either top and the ceiling.
    lower = np.minimum(scene[:, 12], scene[:, 22])
    scene[:, 2] = lower + 0.20
    scene[:, 6] = lower + 0.07 + 0.045 * r[:, 20]

    state = np.zeros((k, 12), np.float32)
    state[:, 0] = (r[:, 21] - 0.5) * 0.18
    state[:, 1] = (r[:, 22] - 0.5) * (0.88 if shifted else 0.58)
    state[:, 2] = 1.14 + 0.25 * r[:, 23]
    state[:, 3:6] = (r[:, 24:27] - 0.5) * 0.2
    state[:, 6:8] = (r[:, 27:29] - 0.5) * 0.05
    state[:, 8] = (r[:, 29] - 0.5) * (0.40 if shifted else 0.24)
    template = (r[:, 30] * 6).astype(int) if split == "train" else np.full(k, 6 if shifted else 0)
    scene = np.repeat(scene, 2, axis=0)
    state = np.repeat(state, 2, axis=0)
    color = np.arange(count) % 2
    left = (color == 0) == scene[:, 7].astype(bool)
    goal = np.stack(
        (scene[:, 0] - 0.65, np.where(left, scene[:, 3], scene[:, 4]), np.full(count, 1.25)), axis=1
    )
    return scene, state, goal.astype(np.float32), np.repeat(template, 2) * 2 + color


def teacher(scene: np.ndarray, state: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Demonstrate the common two-turn route, then approach the specified visible door."""
    x, y, z, vx, vy, vz, roll, pitch, yaw = state[:, :9].T
    first = x < scene[:, 8] + scene[:, 10] - 0.18
    passing = x < scene[:, 18] + scene[:, 20] - 0.18
    bx, by, hx, hy, _ = np.where(first[:, None], scene[:, 8:13], scene[:, 18:23]).T
    side = -np.sign(by)
    lane = by + side * (hy + 0.49)
    lateral = np.where(passing, lane, goal[:, 1]) - y
    vy_ref = np.clip(1.80 * lateral, -1.34, 1.34)
    dx = goal[:, 0] - x
    vx_ref = np.clip(1.65 * dx, -0.6, 1.22)
    gate = np.clip(1.08 * (bx - hx - x), 0.12, 1.22)
    vx_ref = np.where(passing & (side * lateral > 0.24), gate, vx_ref)
    dz = goal[:, 2] + 0.74 * np.clip((dx - 0.60) / 1.30, 0, 1) - z
    # Convert the velocity field to normalized CF21B attitude and thrust setpoints.
    ax = np.clip(3.35 * (vx_ref - vx), -2.15, 2.15)
    ay = np.clip(3.35 * (vy_ref - vy), -2.15, 2.15)
    az = np.clip(5.4 * dz - 3.7 * vz, -1.8, 1.8)
    push = 9.81 + az
    gain = 156.34812197843243 / 139.7494294272397
    c, s = np.cos(yaw), np.sin(yaw)
    rc = np.arctan((s * ax - c * ay) / push) * gain
    pc = np.arctan((c * ax + s * ay) / push) * gain
    yc = np.where(passing, 0, np.clip(np.arctan2(lateral, dx + 0.65) * 0.62, -0.39, 0.39))
    tc = HOVER * push / 9.81 / np.maximum(np.cos(roll) * np.cos(pitch), 0.8)
    return np.clip((np.stack([rc, pc, yc, tc], axis=1) - ORIGIN) / SCALE, -1, 1).astype(np.float32)
