"""No Isaac installation is needed for the causal estimator tests."""

from types import SimpleNamespace

import jax
import jax.numpy as j
import numpy as np
import pytest

from experiment.filter import observer, update
from experiment.train import T, batch, init, objective


@pytest.mark.parametrize("augment", [False, True])
def test_scan_shapes_and_gradients(augment):
    key = jax.random.key(782)
    w = init(key)
    inputs = batch(key, 19, augment)
    assert inputs[-1].shape == (T, 19, 1)
    grad = jax.grad(lambda weights: objective(weights, inputs)[0])(w)
    assert all(np.isfinite(x).all() for x in grad)
    assert np.linalg.norm(grad[-1]) > 0


def test_numpy_gain_parity():
    w = init(jax.random.key(112))
    s = np.random.default_rng(9).normal(size=(3, 3)) * 0.01
    args = (s[0], abs(s[1]), s[2], 0.28, 0.25, 4)
    actual = update(np, tuple(map(np.asarray, w)), *args)
    expected = update(j, w, *args)
    np.testing.assert_allclose(np.stack(actual), np.stack(expected), atol=1e-7)


def test_delayed_gating_and_causality():
    class Fake:
        def __init__(self):
            self.v = SimpleNamespace(t=0.0, v_est=np.array([1.0, 0, 0]))
            self.strategy = "proposed"
            self.fix_count = 0
            self.vision_fn = lambda t: dict(p=np.array([t, 0, 1.0]))
            self.pending = []

        def _vision_update(self):
            t = self.v.t
            if not self.pending:
                self.pending.append((t + 0.45, t, self.vision_fn(t)))
            while self.pending and self.pending[0][0] <= t:
                _, tc, m = self.pending.pop(0)
                if tc > 0:
                    self.fix_count += 1

        def p_hat(self):
            return np.array([51.0, 51, 51])

    m = observer(Fake, constant=0.35)()
    for t in (0.0, 0.25, 0.45, 0.5, 0.8):
        m.v.t = t
        m._vision_update()
        assert m.p_hat()[0] == 51
    m.v.t = 0.96
    m._vision_update()
    np.testing.assert_allclose(m.p_hat(), [0.96, 0.0, 1.0])
    assert not m.captures


def test_gain_scope():
    class Fake:
        def __init__(self):
            self.strategy = "proposed"
            self.vision_fn = None
            self.v = SimpleNamespace(
                t=0.0, v_est=np.ones(3), ctrl=SimpleNamespace(kp=np.ones(3), kv=np.ones(3))
            )

        def _descend(self, ph_hat, yaw_sp):
            np.testing.assert_allclose(self.v.ctrl.kp, [2.25, 2.25, 1])
            np.testing.assert_allclose(self.v.ctrl.kv, [2.25, 2.25, 1])
            raise RuntimeError("test")

    flight = observer(Fake, bandwidth=2.25)()
    import pytest

    with pytest.raises(RuntimeError):
        flight._descend(None, None)
    np.testing.assert_allclose(flight.v.ctrl.kp, np.ones(3))
    np.testing.assert_allclose(flight.v.ctrl.kv, np.ones(3))
