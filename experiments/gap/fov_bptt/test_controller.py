"""Test the standalone policy against the original MuJoCo evaluation path."""

import numpy as np
import pytest

from experiments.gap.fov_bptt.controller import DEFAULT, EXAMPLE, WINDOW, Controller, replay
from experiments.gap.fov_native.native import CROP87, Stream
from zuanfeng import deploy


def test_replay() -> None:
    """A sequence of full frames, cropped inputs and the evaluated actor must agree exactly."""
    assert CROP87 == WINDOW
    with np.load(EXAMPLE) as f:
        rgb, roi, angles = f["rgb"], f["roi"], f["angles"]
    stream = Stream("raw", 87, None, reference=True)
    stream.net.actor = deploy._load(DEFAULT)
    stream.reset()
    commands = np.stack([stream.predict(frame, *rp) for frame, rp in zip(rgb, angles, strict=True)])
    assert commands.shape == (32, 4) and np.isfinite(commands).all()
    actor = Controller()
    np.testing.assert_array_equal(commands, replay(actor, roi, angles))
    np.testing.assert_array_equal(commands, replay(actor, rgb, angles))
    altered = 255 - rgb
    altered[(slice(None), *WINDOW)] = roi
    np.testing.assert_array_equal(commands, replay(actor, altered, angles))


def test_bad_inputs() -> None:
    """Enforce the deployed sensor dimensions, dtype and finite angles."""
    actor = Controller()
    with pytest.raises(ValueError):
        actor.predict(np.zeros((60, 80, 3), np.uint8), 0.0, 0.0)
    with pytest.raises(ValueError):
        actor.predict(np.zeros((204, 350, 3), np.float32), 0.0, 0.0)
    with pytest.raises(ValueError):
        actor.predict(np.zeros((204, 350, 3), np.uint8), np.nan, 0.0)
