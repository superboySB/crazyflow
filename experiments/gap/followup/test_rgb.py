"""Native camera equivalence, loss masking, and per-flight state isolation."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.gap.followup.infer import Specialist
from experiments.gap.followup.rgb import BC4_HIDDEN, PRIMARY, RGBSpecialist
from zuanfeng import deploy

ROOT = Path(__file__).resolve().parents[3]


def gate(tilt: float) -> np.ndarray:
    """Generate a synthetic LED outline at a known angle in the native image plane."""
    z, y = np.ogrid[-240:240, -320:320]
    a = np.deg2rad(tilt)
    u = np.abs(np.cos(a) * y + np.sin(a) * z)
    v = np.abs(np.cos(a) * z - np.sin(a) * y)
    rgb = np.zeros((480, 640, 3), np.uint8)
    rgb[(u <= 74) & (v <= 19) & ((u >= 70) | (v >= 15))] = [38, 230, 255]
    return rgb


class TestNative(unittest.TestCase):
    """Compare to the original actor and the moment-level correction path."""

    def test_fresh_camera(self) -> None:
        """Both checkpoints preserve the original commands on both tilt signs."""
        for angle in (67.0, -68.0):
            original = deploy.RGBPolicy(ROOT / "assets/comparison.npz")
            actors = [RGBSpecialist(), RGBSpecialist(BC4_HIDDEN)]
            rgb = gate(angle)
            for i, frame in enumerate([rgb, np.roll(rgb, 10, axis=1), np.zeros_like(rgb), rgb]):
                rp = (0.03 * i, -0.05 * i)
                command = original.predict(frame, *rp)
                self.assertEqual(original.expert_index, 3)
                for actor in actors:
                    np.testing.assert_array_equal(command, actor.predict(frame, *rp))

    def test_native_recordings(self) -> None:
        """Replay all three packaged camera streams, resetting both actors per flight."""
        with np.load(ROOT / "assets/media/demo-rgb.npz") as data:
            images, rp = data["rgb"], data["roll_pitch"]
        original = deploy.RGBPolicy(ROOT / "assets/comparison.npz")
        actors = [RGBSpecialist(), RGBSpecialist(BC4_HIDDEN)]
        for t, (image, angles) in enumerate(zip(images, rp, strict=True)):
            if t % 32 == 0:
                original.reset()
                for actor in actors:
                    actor.reset()
            expected = original.predict(image, *angles)
            self.assertEqual(original.expert_index, 3)
            for actor in actors:
                np.testing.assert_array_equal(actor.predict(image, *angles), expected)

    def test_loss_and_reset(self) -> None:
        """The missing branch has no access to an image, even across consecutive gaps."""
        rgb = gate(-67.0)
        rp = np.array([0.01, -0.02], np.float32)
        for checkpoint in (PRIMARY, BC4_HIDDEN):
            actor = RGBSpecialist(checkpoint)
            ref = Specialist(checkpoint)
            initial = actor.predict(rgb, *rp)
            np.testing.assert_array_equal(initial, ref.predict_moments(deploy.encode(rgb, rp), *rp))
            with patch.object(deploy, "encode", side_effect=AssertionError("image access")):
                modified = initial * 0.98
                np.testing.assert_array_equal(
                    actor.predict(None, *rp, modified), ref.predict_moments(None, *rp, modified)
                )
                np.testing.assert_array_equal(
                    actor.predict(None, *rp), ref.predict_moments(None, *rp)
                )
            actor.reset()
            with self.assertRaises(ValueError):
                actor.predict(None, *rp)
            np.testing.assert_array_equal(initial, actor.predict(rgb, *rp))

    def test_wrong_sensor(self) -> None:
        """Reject the low-resolution simulator and malformed sensor readings."""
        actor = RGBSpecialist()
        for image in (np.zeros((60, 80, 3), np.uint8), np.zeros((480, 640, 3), np.float32)):
            with self.assertRaises(ValueError):
                actor.predict(image, 0.0, 0.0)
        with self.assertRaises(ValueError):
            actor.predict(gate(67.0), np.nan, 0.0)


if __name__ == "__main__":
    unittest.main()
