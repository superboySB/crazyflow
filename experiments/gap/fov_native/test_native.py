"""Check physical pixel geometry, trigger rules and the original actor independently."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from experiments.gap.followup import run
from experiments.gap.fov import study
from experiments.gap.fov.infer import Controller
from experiments.gap.fov_native.native import Stream, bounds, sensor
from zuanfeng import policy


@pytest.mark.parametrize("width,shape", [
    (80, (480, 640)), (40, (240, 320)), (32, (192, 256)), (24, (144, 192)), (87, (204, 350))
])
def test_pixel_pitch_and_no_exterior_leakage(width, shape):
    rgb = np.zeros((480, 640, 3), np.uint8)
    ys, xs = bounds(width)
    roi = sensor(rgb, width)
    assert roi.shape == (*shape, 3) and roi.dtype == np.uint8
    assert not np.shares_memory(roi, rgb)
    altered = np.full_like(rgb, 255)
    altered[ys, xs] = 0
    a, b = (Stream("raw", width, None) for _ in range(2))
    a.reset()
    b.reset()
    np.testing.assert_array_equal(a.predict(rgb, 0, 0), b.predict(altered, 0, 0))
    np.testing.assert_array_equal(a.q0, b.q0)


def test_pixel_centers():
    y, x = np.indices((480, 640))
    f = 320 / np.tan(np.deg2rad(60))
    expected = ((np.abs(np.rad2deg(np.arctan((x - 319.5) / f))) <= 43.5) &
                (np.abs(np.rad2deg(np.arctan((y - 239.5) / f))) <= 29))
    actual = np.zeros_like(expected)
    actual[bounds(87)] = True
    np.testing.assert_array_equal(actual, expected)


def test_first_frame_and_thresholds():
    class Spy:
        def reset(self):
            self.flags = []

        def step(self, q, roll, pitch, gate):
            self.flags.append(gate)
            return np.zeros(4, np.float32)

    stream = Stream("raw", 40, None)
    stream.net = Spy()
    stream.reset()
    for offset, level in [(7, 26), (8, 26), (7, 25), (55, 8), (55, 7), (55, 0)]:
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[120 + offset, 320, 2] = level
        stream.predict(rgb, 0, 0)
    assert stream.net.flags == [True, False, False, False, True, True]


def test_wide_and_raw_match_expert3():
    a = Stream("wide", 32, None)
    b = Stream("raw", 80, None, reference=True)
    a.reset()
    b.reset()
    rng = np.random.default_rng(12)
    for _ in range(4):
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[180:210, 250:270, 2] = rng.integers(30, 256)
        rp = rng.normal(size=2).astype(np.float32)
        np.testing.assert_allclose(a.predict(rgb, *rp), b.predict(rgb, *rp), atol=1e-6)


@pytest.mark.parametrize("mode", ["b", "v", "h", "vh", "ctrl", "vf", "nof", "f"])
def test_native_weights_inference_matches_training_step(mode):
    """Compare each NumPy decision with JAX from exactly the same previous state."""
    here = Path(__file__).resolve().parent
    actor = run.teacher()
    ctrl = Controller(mode, here.parent / f"fov/weights/seed351-{mode}.npz")
    assert set(ctrl.p) == {"mean", "scale", "w0", "b0", "w1", "b1", "w2", "b2"}
    ctrl.reset()
    with np.load(here / "d455/example.npz") as example:
        q, angles, trace = (example[k][:15] for k in ("q", "angles", "trace"))
    for frame, rp, (edge, peak) in zip(q, angles, trace, strict=True):
        gate = bool(edge > 25.5 or peak <= 7.65)
        n = ctrl.net
        h = jnp.asarray(n.h[None])
        image = jnp.asarray(frame[None])
        obs = policy._inputs(image, jnp.asarray(rp[None]), jnp.asarray(n.last[None]))
        if gate and n.prev is not None:
            z = study.inputs(
                h, jnp.asarray(n.prev[None]), jnp.asarray(n.older[None]), obs[:, 8:], image
            )
            obs = obs.at[:, :8].add(study.forward(ctrl.p, z))
        command, memory = policy._act(actor, obs, h)
        actual = ctrl.step(frame, *rp, gate)
        np.testing.assert_allclose(actual, command[0], atol=2e-5)
        np.testing.assert_allclose(n.h, memory[0], atol=2e-5)
