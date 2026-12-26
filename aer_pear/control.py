"""Relative motion primitives for the 4 Hz CF21B navigation interface.

The controller sees only body-relative odometry and simulated centre clearances.
One instance controls one macro action. Returning None releases control to the
policy. Only code 0 is an episode-level STOP.
"""

from __future__ import annotations

import math
import operator

import numpy as np

from scale_nav.rollout import LIMITS
from scale_nav.tof import BODY_RAYS, MAX_RANGE_M

# Actions 1..7 translate after turning. 8 and 9 rotate in place.
YAW_DEG = (0, -60, -36, -18, 0, 18, 36, 60, -60, 60)
ADVANCE_M = 1.05
MARGIN_M = 0.16
_HORIZONTAL = np.linalg.norm(BODY_RAYS[..., :2].astype(float), axis=-1)
# Unit-sum input shaper fitted to minimize terminal velocity, pitch rate
# and pitch of the CF21B on a straight unobstructed 1.05 m CPU flight.
_FILTER = np.array([0.688, 0.074, 0.238])
_PULSES = 6
_CRUISE_TICKS = _PULSES + len(_FILTER)  # two filter tail ticks + one hold


def ranges(tof: np.ndarray) -> np.ndarray:
    """Minimum horizontal ray lengths in metres, F/R/B/L. Misses remain at 4 m."""
    d = np.asarray(tof, dtype=float)
    if d.shape != (4, 8, 8) or not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("Expected finite nonnegative ranges with shape (4, 8, 8)")
    return np.where(d < MAX_RANGE_M, d * _HORIZONTAL, MAX_RANGE_M).min(axis=(1, 2))


class Motion:
    """Call command before each tick, then observe its realized body displacement."""

    def __init__(self, code: int, guard: bool = True):
        self.code = operator.index(code)
        if not 0 <= self.code < len(YAW_DEG):
            raise ValueError("Motion code must be in 0..9")
        self.guard = guard
        self._target = np.deg2rad(YAW_DEG[self.code])
        self.yaw = 0.0
        self.progress = 0.0
        self.ticks = 0
        self._turn = min(4, int(np.ceil(abs(self._target) / LIMITS[2])))
        self._sent = 0.0
        self._pulses = np.zeros(len(_FILTER))
        self._pending = False

    def command(self, tof: np.ndarray) -> np.ndarray | None:
        """Return forward metres, right metres, clockwise radians, or end of block."""
        if self._pending:
            raise RuntimeError("Call observe before the next command")
        k = self.ticks - self._turn
        spin = self.code >= 8
        if self.code == 0 or k >= (3 if spin else _CRUISE_TICKS):
            return None
        error = self._target - self.yaw
        length = 0.0
        if not spin and k >= 0:
            pulse = 0.0
            if k < _PULSES:
                goal = ADVANCE_M
                if self.guard:
                    # The entire translation follows the chosen heading. Cut
                    # the budget at a frontal return, never choose a new goal.
                    front = ranges(tof)[0]
                    goal = min(goal, self.progress + front - MARGIN_M)
                pulse = np.clip((goal - self._sent) / (_PULSES - k), 0.0, ADVANCE_M / _PULSES)
                self._sent += pulse
            self._pulses[1:] = self._pulses[:-1]
            self._pulses[0] = pulse
            length = float(_FILTER @ self._pulses)
        self._pending = True
        return np.clip([length * np.cos(error), length * np.sin(error), error], -LIMITS, LIMITS)

    def observe(self, delta: np.ndarray) -> None:
        """Integrate scale_nav.geometry.realized, expressed in the pre-tick frame."""
        motion = np.asarray(delta, dtype=float)
        if not self._pending:
            raise RuntimeError("No command awaiting odometry")
        if motion.shape != (3,) or not np.isfinite(motion).all():
            raise ValueError("Expected realized [forward, right, clockwise]")
        error = self._target - self.yaw
        self.progress += motion[0] * np.cos(error) + motion[1] * np.sin(error)
        self.yaw += motion[2]
        self.ticks += 1
        self._pending = False


def should_stop(state, stop_prob, cm, minimum):
    """The two integer displacement components are in the frame before the last move."""
    if not cm or not 1 <= state["flight"]["move"] <= 7 or stop_prob < minimum:
        return False
    odom = state["odometry"]
    return math.hypot(odom["forward_cm"], odom["right_cm"]) <= cm
