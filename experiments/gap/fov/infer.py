"""Streaming camera-ROI controller. Only measured partial moments and IMU are inputs."""

from pathlib import Path

import numpy as np

from experiments.gap.followup.infer import NEUTRAL, Specialist, sigmoid

SPECIALIST = Path(__file__).resolve().parents[1] / "followup/evidence/specialist.npz"


class Controller:
    """Maintain one flight's specialist memory and optionally correct partial views."""

    def __init__(self, mode: str, path: str | Path | None = None) -> None:
        """Load a frozen expert and, for learned correction modes, a residual network."""
        self.net = Specialist(SPECIALIST)
        self.mode = mode
        self.p = None
        if mode not in ("raw", "wide", "old"):
            if path is None:
                raise ValueError("Pass a trained correction checkpoint")
            with np.load(path, allow_pickle=False) as f:
                self.p = dict(f)

    def reset(self) -> None:
        """Clear the GRU, observation history and previous command before a new flight."""
        self.net.reset()

    def step(
        self,
        q: np.ndarray,
        roll: float,
        pitch: float,
        gate: bool,
        previous_command: np.ndarray | None = None,
    ) -> np.ndarray:
        """Consume eight measured moments and roll and pitch in radians.

        Set gate for a bright edge or dark image. The first call always uses the
        measurement. Supply previous_command when the executed command differed
        from the last prediction. The output contains roll and pitch targets in
        radians, yaw rate in radians per second and a thrust fraction.
        """
        n = self.net
        q = np.asarray(q, np.float32)
        if q.shape != (8,) or not np.isfinite(q).all():
            raise ValueError("Need 8 measured moments, even for an empty view")
        if gate and n.prev is not None:
            if self.mode == "old":
                return n.predict_moments(None, roll, pitch, previous_command)
            if self.p is not None:
                last = (
                    n.last if previous_command is None else np.asarray(previous_command, np.float32)
                )
                side = np.r_[np.array([roll, pitch], np.float32) * 3, (last - NEUTRAL) * 3]
                # Match the 128 features used by study.inputs in the same order.
                x = np.r_[
                    n.h,
                    n.prev[:8],
                    n.prev[:8] - n.older[:8],
                    side[:2],
                    side[:2] - n.prev[8:10],
                    side[2:],
                    q,
                ]
                p = self.p
                x = (x - p["mean"]) / p["scale"]
                for i in range(3):
                    x = x @ p[f"w{i}"] + p[f"b{i}"]
                    if i < 2:
                        x *= sigmoid(x)
                q = q + x
        return n.predict_moments(q, roll, pitch, previous_command)
