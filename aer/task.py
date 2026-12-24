"""Paired RGB door approaches. Scene data and target coordinates are privileged."""

from __future__ import annotations

import numpy as np

from aer.physics import HOVER

HZ = 20
STEPS = 170
RADIUS = 0.105
ORIGIN = np.array([0.0, 0.0, 0.0, HOVER], np.float32)
SCALE = np.array([0.28, 0.28, 0.80, 0.15], np.float32)
SEEDS = {
    "train": 92001,
    "validation": 72001,
    "test": 52001,
    "shift": 32001,
    "final": 12527,
    "hard": 84023,
    "confirm": 126079,
    "repeat": 131797,
}


type Cases = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def sample(count: int, split: str, index: int = 0, *, layout: str = "center") -> Cases:
    """Adjacent rows are the very same world with opposite commands. No seed in observations."""
    if layout in ("slalom", "parallel", "routes"):
        from aer import slalom

        scene, state, goal, text = slalom.sample(count, split, index)
        # Mirror the second cabinet only. Both commands retain the same room.
        if layout == "parallel":
            scene[:, 19] *= -1
        elif layout == "routes":
            scene[np.arange(count) // 2 % 2 == 1, 19] *= -1
        return scene, state, goal, text
    if count % 2 or count < 2:
        raise ValueError("Use an even batch size for paired goals")
    k = count // 2
    r = np.random.default_rng(np.random.SeedSequence([SEEDS[split], index]))

    def u(lo: float, hi: float) -> np.ndarray:
        return r.uniform(lo, hi, k)

    hard = split in ("hard", "confirm", "repeat")
    shifted = hard or split in ("shift", "final")
    scene = r.random((k, 18)).astype(np.float32)
    scene[:, 0] = u(4.35, 5.85) if not shifted else u(5.85, 6.35)
    scene[:, 1] = u(2.95, 3.6)
    scene[:, 2] = u(2.85, 3.45)
    scene[:, 3] = u(1.13, 1.73)
    scene[:, 4] = -u(1.13, 1.73)
    scene[:, 5] = u(0.95, 1.25)
    scene[:, 6] = u(2.18, 2.44)
    scene[:, 7] = r.integers(2, size=k)
    scene[:, 8] = scene[:, 0] * u(0.39, 0.55)
    scene[:, 9] = u(-0.27, 0.27)
    scene[:, 10] = u(0.26, 0.49)
    scene[:, 11] = u(0.74, 1.28)
    scene[:, 12] = u(1.48, 1.64) if not shifted else u(1.64, 1.90)
    scene[::4, 12] = 0
    state = np.zeros((k, 12), np.float32)
    state[:, 0] = u(-0.12, 0.12)
    state[:, 1] = u(-0.40, 0.40) if not shifted else u(-0.60, 0.60)
    state[:, 2] = u(1.15, 1.38)
    state[:, 3:6] = r.uniform(-0.1, 0.1, (k, 3))
    state[:, 6:8] = r.uniform(-0.025, 0.025, (k, 2))
    state[:, 8] = u(-0.11, 0.11) if not shifted else u(-0.19, 0.19)
    if layout not in ("center", "mixed", "tall", "flank", "wide", "screen"):
        raise ValueError("Unknown room layout")
    if layout in ("wide", "screen") or hard:
        broad = not hard
        scene[:, 0] = u(4.25, 6.65) if broad else u(6.35, 6.90)
        state[:, 1] = u(-0.72, 0.72) if broad else u(-0.83, 0.83)
        state[:, 8] = u(-0.205, 0.205) if broad else u(-0.245, 0.245)
        scene[:, 8] = scene[:, 0] * u(0.375, 0.54)
        scene[:, 9] = u(-0.33, 0.33)
        scene[:, 6] = u(2.24, 2.54) if broad else u(2.18, 2.44)
    if layout != "center":
        # The same camera, start and goal can require opposite changes in course.
        # Tall cabinets cannot be overflown at the demonstrations' nominal cruise height.
        tall = u(1.86, 1.98) if not shifted else u(1.98, 2.13)
        if layout == "wide":
            tall = u(1.83, 2.21)
        if hard:
            tall = u(2.13, 2.27)
        side = r.choice([-1.0, 1.0], k)
        sizes = u(0.86, 1.18)
        edge = u(-0.12, 0.48)
        side_mask = (
            np.arange(k) % 8 >= 4 if layout in ("mixed", "wide") else np.full(k, layout == "flank")
        )
        scene[side_mask, 9] = (side * (sizes + edge))[side_mask]
        scene[side_mask, 11] = sizes[side_mask]
        scene[side_mask, 8] = (scene[:, 0] * u(0.36, 0.48))[side_mask]
        scene[:, 12] = tall
        if layout in ("mixed", "wide"):
            scene[::8, 12] = 0
            scene[1::8, 12] = u(1.48, 1.64)[1::8]
    if layout == "screen":
        # Independent training distribution for visually occluded, central obstacles.
        scene[:, 0] = u(5.2, 7.0)
        scene[:, 8] = scene[:, 0] * u(0.375, 0.54)
        scene[:, 12] = u(1.95, 2.35)
        scene[:, 6] = u(2.16, 2.52)
    scene = np.repeat(scene, 2, axis=0)
    state = np.repeat(state, 2, axis=0)
    color = np.arange(count) % 2
    goal = np.stack(
        [
            scene[:, 0] - 0.65,
            np.where((color == 0) == scene[:, 7].astype(bool), scene[:, 3], scene[:, 4]),
            np.full(count, 1.25),
        ],
        axis=1,
    ).astype(np.float32)
    template = (
        r.integers(6, size=k)
        if split == "train"
        else np.full(k, 7 if hard else 6 if shifted else 0)
    )
    return scene, state, goal, np.repeat(template, 2) * 2 + color


def sensors(state: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Heading-relative velocity, altimeter, attitude, body rates and previous command."""
    yaw = state[..., 8]
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy = state[..., 3], state[..., 4]
    v = np.stack(
        [vx * c + vy * s, -vx * s + vy * c, state[..., 5] * 3, (state[..., 2] - 1.25) * 3], axis=-1
    )
    return np.concatenate(
        (v, state[..., 6:9] * [5, 5, 2], state[..., 9:12], previous), axis=-1
    ).astype(np.float32)


def attitude(a: np.ndarray) -> np.ndarray:
    """Convert normalized controls to roll, pitch, yaw (rad) and thrust (N)."""
    return ORIGIN + np.clip(a, -1.0, 1.0) * SCALE


def contact(scene: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Check sphere centres against the room and cabinet at 500 Hz, including reset."""
    x, y, z = path.transpose(2, 0, 1)
    wall = (
        (x < -1 + RADIUS)
        | (x > scene[:, 0] - RADIUS)
        | (np.abs(y) > scene[:, 1] - RADIUS)
        | (z < RADIUS)
        | (z > scene[:, 2] - RADIUS)
    )
    dx = np.maximum(np.abs(x - scene[:, 8]) - scene[:, 10], 0)
    dy = np.maximum(np.abs(y - scene[:, 9]) - scene[:, 11], 0)
    dz = np.maximum(z - scene[:, 12], 0)
    box = (scene[:, 12] > 0) & (dx * dx + dy * dy + dz * dz <= RADIUS**2)
    if scene.shape[1] == 23:
        dx = np.maximum(np.abs(x - scene[:, 18]) - scene[:, 20], 0)
        dy = np.maximum(np.abs(y - scene[:, 19]) - scene[:, 21], 0)
        dz = np.maximum(z - scene[:, 22], 0)
        box |= (scene[:, 22] > 0) & (dx * dx + dy * dy + dz * dz <= RADIUS**2)
    return wall | box


def obstruction(scene: np.ndarray, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Identify scenes where a straight flight to the hover point would hit an obstacle."""
    line = start[None, :, :3] + np.linspace(0, 1, 181, dtype=np.float32)[:, None, None] * (
        goal - start[:, :3]
    )
    return contact(scene, line).any(0)


def arrived(state: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Test both position and speed at the end of a control step."""
    err = state[:, :3] - goal
    return (
        (np.linalg.norm(err[:, :2], axis=1) < 0.45)
        & (np.abs(err[:, 2]) < 0.28)
        & (np.linalg.norm(state[:, 3:6], axis=1) < 0.35)
    )


def teacher(
    scene: np.ndarray,
    state: np.ndarray,
    goal: np.ndarray,
    *,
    peek: bool = False,
    survey: bool = False,
    high: bool = False,
    loft: bool = False,
) -> np.ndarray:
    """Training-only velocity field, converted to direct attitude demonstrations."""
    if scene.shape[1] == 23:
        from aer import slalom

        return slalom.teacher(scene, state, goal)
    high = high or loft
    x, y, z, vx, vy, vz, roll, pitch, yaw = state[:, :9].T
    dx, dy, dz = (goal - state[:, :3]).T
    sign = np.sign(goal[:, 1])
    bx, by, hx, hy, h = scene[:, 8:13].T
    remain = bx - hx - x
    passing = (h > 0) & (x < bx + hx + 0.21)
    outer = by + sign * (hy + 0.45)
    lane = sign * np.maximum(sign * goal[:, 1], sign * outer)
    # If a cabinet blocks the outer corridor next to the goal, use its inner edge.
    inner = (np.abs(by) > 0.65) & (by * sign > 0)
    lane = np.where(inner, by - sign * (hy + 0.43), lane)
    side_err = lane - y
    # Hold the outer lane until the rear of the cabinet clears the body.
    lateral = np.where(passing, side_err, dy)
    limit = 1.22 if high else 1.04
    vy_ref = np.clip(lateral * (1.83 if high else 1.6), -limit, limit)
    vx_ref = np.clip(1.48 * dx, -0.62, 1.36 if high else 1.12)
    gate = np.clip(0.12 + 1.05 * (remain - 0.10), 0.10, 1.12)
    clearance = np.where(inner, -sign, sign) * side_err
    vx_ref = np.where(passing & (clearance > 0.18), np.minimum(vx_ref, gate), vx_ref)
    gate_view = 1.0
    if peek or survey or high:
        # Lift for a view of both doors before choosing a side. Supervision only.
        # At cruise, still pass around the obstacle instead of cutting the corner.
        lift, release = (0.74, 1.89) if survey else (0.56, 1.50)
        if high:
            lift, release = 0.94, 2.06
        if loft:
            lift, release = 1.18, 2.30
        dz = dz + lift * np.clip((dx - 1.15) / 1.15, 0, 1)
        gate_view = np.maximum(
            np.clip((z - release) / (0.10 if survey or high else 0.19), 0, 1),
            np.clip((2.4 - dx) / 0.55, 0, 1),
        )
        vx_ref = vx_ref * gate_view
        vy_ref = vy_ref * gate_view
    # Predict the response during the fitted attitude lag.
    ax = np.clip(3.35 * (vx_ref - vx), -2.15, 2.15)
    ay = np.clip(3.35 * (vy_ref - vy), -2.15, 2.15)
    az = np.clip(5.4 * dz - 3.7 * vz, -1.8, 1.8)
    push = 9.81 + az
    gain = 156.34812197843243 / 139.7494294272397
    c, s = np.cos(yaw), np.sin(yaw)
    rc = np.arctan((s * ax - c * ay) / push) * gain
    pc = np.arctan((c * ax + s * ay) / push) * gain
    yc = (
        np.clip(np.arctan2(dy, np.maximum(dx + 0.65, 0.9)) * 0.55, -0.32, 0.32)
        * 1.13946
        * gate_view
    )
    tc = HOVER * push / 9.81 / np.maximum(np.cos(roll) * np.cos(pitch), 0.8)
    act = np.stack([rc, pc, yc, tc], axis=1)
    return np.clip((act - ORIGIN) / SCALE, -1.0, 1.0).astype(np.float32)
