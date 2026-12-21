"""Loopback waypoint policy at 4 Hz with body-frame odometry and optional ToF."""

import base64
import json
from dataclasses import dataclass
from http.client import HTTPConnection
from uuid import uuid4

import numpy as np

from .student_client import RGB_SHAPE, StudentClient
from .teacher import Decision


def vector(value, size):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite {size}-vector")
    return value


@dataclass(frozen=True)
class WaypointDecision(Decision):
    waypoint: np.ndarray
    base: np.ndarray


def braking_band(clearance):
    """Keep the last command length exact and compress the guard's intervention horizon."""
    return np.minimum(clearance + np.clip(2 * (clearance - 0.14), 0, 0.56), 4.0).astype("<f4")


def surface_proxy(clearance):
    """Map centre clearance to the input convention of a wall-trained controller.

    Restore one baked radius (0.10 m) and remove one 4 Hz anticipation
    step (0.14 m) in open space. Taper to zero at contact so the last
    command cannot be justified by an artificial minimum clearance.
    """
    margin = np.minimum(0.24, 0.8 * clearance)
    return np.minimum(clearance + margin, 4.0).astype("<f4")


def approach_stop(waypoint, front, displacement):
    """A short, initially visible target may end at the first obstructing surface."""
    x, y = waypoint
    return bool(displacement >= 1.0 and 0 < x <= 1.5 and abs(y) <= 0.6 * x and front <= 0.55)


class WaypointClient(StudentClient):
    """A fresh random session for each episode. Never retry a possibly consumed frame."""

    uses_odometry = True

    def __init__(self, url, planner, stop_threshold=0.5, stop_confirmations=2, timeout=30):
        super().__init__(url, stop_threshold, stop_confirmations, timeout)
        if planner not in ("direct", "tof"):
            raise ValueError("Unknown waypoint planner")
        self.use_tof = planner == "tof"

    noise = False
    approach = False
    proxy = False
    band = False

    def reset(self, instruction, seed=None):
        super().reset(instruction, seed)
        self.launch = np.zeros(2)
        self.yaw = 0.0
        if self.noise:
            if seed is None:
                raise ValueError("Paired perturbations require an episode seed")
            self.rng = np.random.default_rng([231, int(seed)])
            self.bias = self.rng.normal(size=3) * [0.03, 0.03, 0.002]
        self.session = uuid4().hex

    def _send(self, body, state):
        headers = {
            "Content-Type": "application/octet-stream",
            "X-State": base64.b64encode(json.dumps(state, allow_nan=False).encode()).decode(
                "ascii"
            ),
        }
        conn = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request("POST", "/act", body, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Waypoint HTTP {response.status}: {response.read(512)!r}")
            return json.load(response)
        finally:
            conn.close()

    def act(self, rgb, previous, *, odometry, tof=None):
        if self.instruction is None:
            raise RuntimeError("Call reset() before sending an observation")
        if rgb.shape != RGB_SHAPE or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [288,512,3]")
        previous = vector(previous, 3)
        odometry = vector(odometry, 3)
        if not self.stop_probabilities and (previous.any() or odometry.any()):
            raise ValueError("Initial command and odometry must be zero")
        if self.use_tof != (tof is not None):
            raise ValueError("ToF does not match planner")
        body = rgb.tobytes()
        if tof is not None:
            meters = np.asarray(tof, dtype="<f4")
            if meters.shape != (4, 8, 8) or not np.isfinite(meters).all() or np.any(meters < 0):
                raise ValueError("Expected ToF in meters [4,8,8]")
            if self.noise:
                # Paired synthetic stress test. No correction based on hidden state.
                measured = np.clip(meters + self.rng.normal(0, 0.03, meters.shape), 0, 4)
                missing = (meters >= 4) | (self.rng.random(meters.shape) < 0.05)
                meters = np.where(missing, 4.0, measured).astype("<f4")
                if self.stop_probabilities:
                    odometry = odometry.copy()
                    odometry[:2] *= 1 + self.bias[:2]
                    odometry[2] += self.bias[2]
                    odometry += self.rng.normal(size=3) * [0.005, 0.005, 0.005]
            encoded = surface_proxy(meters) if self.proxy else meters
            body += (braking_band(meters) if self.band else encoded).tobytes()
        state = {
            "instruction": self.instruction,
            "previous": previous.tolist(),
            "step": len(self.stop_probabilities),
            "session": self.session,
            "odometry": odometry.tolist(),
        }
        self.instruction = None
        response = self._send(body, state)
        delta = vector(response["delta"], 3)
        waypoint = vector(response["waypoint"], 2)
        base = vector(response["base"], 3)
        p = float(response["stop"])
        if not 0 <= p <= 1:
            raise ValueError("Invalid STOP probability")
        if self.approach:
            from .waypoint_tracking import rotate

            self.launch += rotate(odometry[:2], self.yaw)
            self.yaw += odometry[2]
            if approach_stop(waypoint, meters[0].min(), np.linalg.norm(self.launch)):
                p = 1.0
        self.stop_probabilities.append(p)
        self.consecutive = self.consecutive + 1 if p >= self.threshold else 0
        stop = self.consecutive >= self.confirmations
        if not stop:
            self.instruction = state["instruction"]
        return WaypointDecision(None if stop else delta, stop, False, waypoint, base)
