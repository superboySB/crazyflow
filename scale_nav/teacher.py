"""Stateful ScaleNav client. Keep the 5B PyTorch stack out of the simulator."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from dataclasses import dataclass
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

# Match the simulation settings in eval_habitatgs.yaml.
EVAL_STOP = {
    "motion_stop_n_frames": 9,
    "motion_stop_xy_threshold_m": 0.015,
    "motion_stop_yaw_threshold_rad": 0.015,
    "min_steps_before_stop": 0,
    "exec_horizon_frames": 0,
}


def episode_seed(scene_id: str, episode_id: str, base: int = 42) -> int:
    """Match the order-independent schedule in awm.habitat_extensions.eval_seed."""
    key = f"{scene_id}\x1f{episode_id}".encode()
    offset = hashlib.blake2s(key, digest_size=4, person=b"AWMEVAL").digest()
    return (base + int.from_bytes(offset, "little")) % (2**32)


@dataclass(frozen=True)
class Decision:
    """A raw 250 ms displacement in forward m, right m, clockwise rad."""

    delta: np.ndarray | None
    stop: bool
    stop_after_action: bool


class ScaleNavTeacher:
    """One client per server. Always reset after an episode or failed request."""

    def __init__(self, url: str = "http://127.0.0.1:8620", timeout: float = 180):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self._step = None

    def _post(self, endpoint: str, payload: dict) -> dict:
        # An error may occur after the server consumed a frame. Never retry it.
        self._step = None
        request = Request(
            self.url + endpoint,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=self.timeout) as stream:
            result = json.load(stream)
        if result.get("dt") != 0.25:
            raise ValueError("ScaleNav requires a 4 Hz server")
        return result

    def reset(self, instruction: str, *, seed: int | None = None) -> None:
        self._step = None
        if not instruction.strip():
            raise ValueError("Empty instruction")
        overrides = dict(EVAL_STOP)
        if seed is not None:
            overrides["eval_seed"] = seed
        result = self._post("/reset", {"instruction": instruction, "overrides": overrides})
        if not result["ok"] or result["next_action_step"] != 0 or result["timestep_protocol"] != 1:
            raise ValueError("Invalid ScaleNav episode reset")
        if result["overrides_applied"] != overrides:
            raise ValueError("Server ignored evaluation settings. For seeds use serve_teacher.py")
        self._step = 0

    def act(self, rgb: np.ndarray) -> Decision:
        step = self._step
        if step is None:
            raise RuntimeError("Call reset() before sending an observation")
        if rgb.shape != (288, 512, 3) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB [288,512,3]")
        stream = io.BytesIO()
        Image.fromarray(rgb).save(stream, format="PNG", compress_level=1)
        result = self._post(
            "/act",
            {
                "timestep_protocol": 1,
                "sample_step": step,
                "frame_seq": step,
                "frame_monotonic_s": time.monotonic(),
                "rgb_b64": base64.b64encode(stream.getvalue()).decode("ascii"),
            },
        )
        if any(
            type(result[key]) is not bool for key in ("stop", "stop_after_action", "confirm_stop")
        ):
            raise ValueError("Invalid ScaleNav STOP flags")
        if result["confirm_stop"]:
            raise ValueError("Confirmation must be disabled for simulation evaluation")
        if result["stop"]:
            if result["delta"] is not None:
                raise ValueError("Unexpected delta on immediate STOP")
            return Decision(None, True, False)
        delta = np.asarray(result["delta"], dtype=np.float32)
        if result["action_step"] != step or delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("Invalid or out-of-order ScaleNav action")
        final = result["stop_after_action"]
        if not final:
            self._step = step + 1
        return Decision(delta, False, final)
