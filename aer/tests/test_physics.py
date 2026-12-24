"""Verify attitude control against the public simulator and the fitted CF21B parameters."""

import numpy as np
import pytest

from aer.physics import HOVER, PHYSICS_HZ, Flight

pytest.importorskip("crazyflow")

N = 8


def _at_hover() -> tuple[np.ndarray, np.ndarray]:
    state = np.zeros((N, 12), np.float32)
    state[:, 2] = 1.4
    action = np.zeros((N, 4), np.float32)
    action[:, 3] = HOVER
    return state, action


@pytest.fixture(scope="module")
def flight():
    """Keep the same world count for all checks to reuse JAX compilation."""
    f = Flight(_at_hover()[0])
    yield f
    f.close()


def test_hover_and_nonzero_yaw(flight: Flight) -> None:
    """Hold eight different headings, compensating for the fitted yaw gain."""
    initial, cmd = _at_hover()
    params = flight.sim.data.params
    gravity = -float(params.gravity_vec[2])
    thrust = (float(params.mass[0]) * gravity - float(params.acc_coef[0])) / float(
        params.cmd_f_coef[0]
    )
    assert HOVER == pytest.approx(thrust)
    initial[:, 8] = np.linspace(-1.1, 1.1, N)
    cmd[:, 2] = initial[:, 8] * (-float(params.rpy_coef[2]) / float(params.cmd_rpy_coef[2]))
    flight.reset(initial)
    for _ in range(2 * flight.hz):
        flight.step(cmd)
    np.testing.assert_allclose(flight.state, initial, atol=3e-5, rtol=0)


def test_control_signs_and_isolation(flight: Flight) -> None:
    """Apply one axis per world and check the direction and direct thrust response."""
    initial, cmd = _at_hover()
    flight.reset(initial)
    cmd[0, 0] = cmd[1, 1] = 0.12
    cmd[2, 2] = 0.3
    cmd[3, 3] += 0.02
    cmd[4, 3] -= 0.02
    for _ in range(10):
        state = flight.step(cmd)
    assert state[0, 1] < -0.04 and state[0, 6] > 0.08
    assert state[1, 0] > 0.04 and state[1, 7] > 0.08
    assert 0.2 < state[2, 8] < 0.35
    assert state[3, 2] > 1.44 and state[4, 2] < 1.36
    np.testing.assert_allclose(state[:2, :2].diagonal(), 0, atol=1e-6)
    np.testing.assert_allclose(state[5:], initial[5:], atol=2e-6)


def test_swept_trace_matches_native_sim(flight: Flight) -> None:
    """Every recorded tick must match a native step with identical commands."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(31)
    initial, cmd = _at_hover()
    initial += rng.uniform(-0.1, 0.1, initial.shape)
    cmd += rng.uniform(-0.08, 0.08, cmd.shape)
    flight.reset(initial)
    assert flight.trace.shape == (1, N, 3)
    actual = flight.step(cmd)
    path = flight.trace
    ticks = PHYSICS_HZ // flight.hz
    assert path.shape == (ticks + 1, N, 3)
    assert actual.dtype == path.dtype == np.float32
    np.testing.assert_array_equal(path[0], initial[:, :3])
    np.testing.assert_array_equal(path[-1], actual[:, :3])
    flight.reset(initial)
    ref = flight.sim
    ref.attitude_control(cmd[:, None])
    for sample in path[1:]:
        ref.step()
        np.testing.assert_allclose(sample, ref.data.states.pos[:, 0], atol=2e-6)
    s = ref.data.states
    angles = Rotation.from_quat(np.asarray(s.quat[:, 0])).as_euler("xyz")
    expected = np.column_stack((s.pos[:, 0], s.vel[:, 0], angles, s.ang_vel[:, 0]))
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    flight.reset(initial)
    np.testing.assert_array_equal(flight.step(cmd), actual)


def test_reject_invalid_batches(flight: Flight) -> None:
    """Reject broadcasting, nonfinite actions and ambiguous sampling rates."""
    initial, cmd = _at_hover()
    with pytest.raises(ValueError):
        Flight(initial, hz=30)
    with pytest.raises(ValueError):
        flight.reset(initial[:1])
    with pytest.raises(ValueError):
        flight.step(cmd[0])
    cmd[0, 1] = np.nan
    with pytest.raises(ValueError):
        flight.step(cmd)
