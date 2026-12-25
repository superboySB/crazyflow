"""Frozen post-training room families. Never used to generate training demonstrations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from aer.task import Cases

LAYOUTS = ("pillar", "islands", "gate", "funnel", "switchback", "splitter")
CONTROLS = ("single", "double")
SEED = 71839032  # Fresh room draw, fixed before evaluating the clean retraining run.
COUNT = 1024


def sample(count: int, layout: str) -> Cases:
    """Draw red/blue pairs. All six novel families have disjoint obstacle support."""
    if layout not in LAYOUTS + CONTROLS or count < 2 or count % 2:
        raise ValueError("Unknown holdout layout or invalid number of episodes")
    if layout in CONTROLS:
        from aer.task import sample as familiar

        # Familiar geometry, fresh room draw. Use one language template throughout.
        sc, init, goal, cmd = familiar(
            count, "repeat", SEED, layout="tall" if layout == "single" else "slalom"
        )
        return sc, init, goal, 12 + cmd % 2
    k = count // 2
    rng = np.random.default_rng([SEED, LAYOUTS.index(layout)])
    r = rng.random((k, 48)).T

    def u(i: int, a: float, b: float) -> np.ndarray:
        return a + (b - a) * r[i]

    columns = {"pillar": 18, "switchback": 28, "splitter": 28}
    sc = np.empty((k, columns.get(layout, 23)), np.float32)
    sc[:, 0] = u(0, 6.35, 6.70)
    half = sc[:, 1] = u(1, 2.88, 3.30)
    sc[:, 2] = u(2, 2.45, 2.60)
    sc[:, 3] = u(3, 1.13, 1.50)
    sc[:, 4] = -u(4, 1.13, 1.50)
    sc[:, 5] = u(5, 0.97, 1.18)
    sc[:, 6] = u(6, 2.18, 2.32)
    sc[:, 7] = r[7] < 0.5
    sc[:, 13:18] = r[8:13].T
    side = np.where(r[13] < 0.5, 1.0, -1.0)

    def box(j: int, x: np.ndarray, y: np.ndarray, hy: np.ndarray) -> None:
        start = (8, 18, 23)[j]
        sc[:, start : start + 5] = np.stack(
            [x, y, u(14 + j, 0.15, 0.19), hy, sc[:, 2] - u(17 + j, 0.12, 0.18)], 1
        )

    if layout == "pillar":
        box(0, u(20, 2.28, 2.72), u(21, -0.12, 0.12), u(22, 0.23, 0.34))
    elif layout == "islands":
        for j, x in enumerate((1.65, 3.70)):
            box(
                j,
                x + u(20 + j, -0.12, 0.12),
                (-1) ** j * side * u(22 + j, 0.62, 0.78),
                u(24 + j, 0.72, 0.87),
            )
    elif layout in ("gate", "splitter"):
        gate = layout == "gate"
        x = u(20, 2.40, 2.70) if gate else u(20, 1.60, 1.80)
        y = side * (u(21, 0.70, 0.88) if gate else u(21, 0.32, 0.48))
        gap = u(22, 1.24, 1.60) if gate else u(22, 1.35, 1.65)
        for j, sign in enumerate((1, -1)):
            edge = y + sign * gap / 2
            box(j, x, (sign * half + edge) / 2, (half - sign * edge) / 2)
        if not gate:
            box(2, u(23, 3.84, 4.06), u(24, -0.06, 0.06), u(25, 0.43, 0.56))
    else:
        narrow = layout == "funnel"
        for j, x in enumerate((1.7, 3.8) if narrow else (1.20, 3.03, 4.86)):
            sign = (-1) ** j * side
            inner = u(20 + j, 0.45, 0.73) if narrow else -u(20 + j, 0.10, 0.20)
            box(j, x + u(23 + j, -0.07, 0.07), sign * (half + inner) / 2, (half - inner) / 2)
    state = np.zeros((k, 12), np.float32)
    state[:, 0] = u(27, -0.05, 0.05)
    state[:, 1] = u(28, -0.23, 0.23)
    state[:, 2] = u(29, 1.14, 1.36)
    state[:, 3:6] = (r[30:33].T - 0.5) * 0.16
    state[:, 6:8] = (r[33:35].T - 0.5) * 0.04
    state[:, 8] = u(35, -0.12, 0.12)
    sc = sc.repeat(2, 0)
    color = np.arange(count) % 2
    left = (color == 0) == sc[:, 7].astype(bool)
    goal = np.stack([sc[:, 0] - 0.65, np.where(left, sc[:, 3], sc[:, 4]), np.full(count, 1.25)], 1)
    return sc, state.repeat(2, 0), goal.astype(np.float32), 12 + color
