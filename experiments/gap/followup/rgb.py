"""Native 640x480 camera adapter for expert 3, validated at |gate roll| = 65–70 degrees."""

from pathlib import Path

import numpy as np

from zuanfeng import deploy

from .infer import Specialist

EVIDENCE = Path(__file__).resolve().parent / "evidence"
PRIMARY = EVIDENCE / "specialist.npz"
BC4_HIDDEN = EVIDENCE / "specialist-bc4hidden.npz"


class RGBSpecialist:
    """One stateful 25 Hz stream for the fixed specialist, without expert routing."""

    def __init__(self, checkpoint: str | Path = PRIMARY) -> None:
        """Load either packaged corrector and its frozen 3rd-index GRU."""
        self._actor = Specialist(checkpoint)

    def reset(self) -> None:
        """Clear history, memory, and command state before each flight."""
        self._actor.reset()

    def predict(
        self,
        rgb: np.ndarray | None,
        roll: float,
        pitch: float,
        previous_command: np.ndarray | None = None,
    ) -> np.ndarray:
        """Consume a uint8 (480,640,3) frame or a known loss, plus two measured angles.

        Roll and pitch are radians. The first frame is required. The returned
        command is roll, pitch (rad), yaw rate (rad/s), thrust fraction.
        Override previous_command if the last output was modified downstream.
        """
        angles = np.asarray([roll, pitch], np.float32)
        if angles.shape != (2,) or not np.isfinite(angles).all():
            raise ValueError("Expected two finite scalar roll and pitch angles in radians")
        frame = None if rgb is None else deploy.encode(np.asarray(rgb), angles)
        return self._actor.predict_moments(frame, *angles, previous_command=previous_command)
