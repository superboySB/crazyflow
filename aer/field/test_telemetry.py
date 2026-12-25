"""Cross-check the flight instruments against a CPU-only scale-nav 39ca5980 simulation."""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING

import jax
import numpy as np
import pytest
from scale_nav.flight import Flight
from scipy.spatial.transform import Rotation

from aer.field.telemetry import Replay

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData


@pytest.fixture(scope="module")
def reference() -> tuple:
    """Fly two real 250 ms intervals, then inspect the first six ticks of braking."""
    flight = Flight("cpu")
    start = flight.reset([0.42, -0.18, 0.35, -3.07])
    actions = [[0.108, 0.032, 0.16], [0.0, 0.0, 0.0]]
    poses = [start.tolist()]
    states = [flight.sim.data]
    for action in actions:
        poses.append(flight.step(action)[-1].tolist())
        states.append(flight.sim.data)
    # The zero-motion interval has one constant state setpoint. Recover it from
    # Flight.step itself, without reconstructing the replay's setpoint schedule.
    from crazyflow.sim.functional import state_control

    step = jax.jit(flight.sim.build_step_fn())
    data = state_control(states[1], states[-1].controls.state.cmd)
    brake = []
    for _ in range(6):
        data = step(data)
        brake.append(data)
    row = dict(
        case_id="synthetic",
        policy="reference",
        poses=poses,
        commands=[
            dict(issued_action3=cmd, collision_tick=None, collision_tick_fraction=None)
            for cmd in actions
        ],
        termination="model_stop",
        elapsed_s=0.5,
    )
    return Replay("cpu", batch=2), row, states, brake


def _command(frame: np.ndarray, data: SimData) -> None:
    cmd = np.asarray(data.controls.attitude.cmd[0, 0], dtype=float)
    np.testing.assert_allclose(frame[:3], np.rad2deg(cmd[:3]), atol=0.002, rtol=0)
    assert frame[3] == pytest.approx(cmd[3], abs=1e-5)


def _state(
    frame: np.ndarray, before: SimData, after: SimData | None = None, fraction: float = 0
) -> None:
    a, b = before.states, (before if after is None else after).states

    def value(field: str) -> np.ndarray:
        return sum(
            w * np.asarray(getattr(s, field)[0, 0], float)
            for w, s in [(1 - fraction, a), (fraction, b)]
        )

    start, finish = [Rotation.from_quat(np.asarray(s.quat[0, 0])) for s in (a, b)]
    interpolated = start * Rotation.from_rotvec(fraction * (start.inv() * finish).as_rotvec())
    displayed = Rotation.from_euler("xyz", frame[4:7], degrees=True)
    assert (displayed.inv() * interpolated).magnitude() < 3e-5
    np.testing.assert_allclose(frame[8:11], value("pos"), rtol=0, atol=6e-5)
    np.testing.assert_allclose(frame[11:14], value("vel"), rtol=0, atol=6e-5)
    np.testing.assert_allclose(frame[14:17], np.rad2deg(value("ang_vel")), rtol=0, atol=0.02)
    rpm = value("rotor_vel")
    np.testing.assert_allclose(frame[17:21], rpm, rtol=0, atol=0.6)
    thrust = (4.407354891648379e-10 * rpm**2 - 3.133427287299859e-7 * rpm).sum()
    assert frame[7] == pytest.approx(thrust, abs=1e-5)


def test_control_boundaries(reference: tuple) -> None:
    """At the switch show the new target and old state. At STOP keep the last applied target."""
    replay, row, states, brake = reference
    short = dict(row, poses=row["poses"][:2], commands=row["commands"][:1], elapsed_s=0.25)
    full, early = map(np.asarray, replay.read([row, short]))
    assert full.shape == (3, 21) and early.shape == (2, 21)
    assert replay.hover == pytest.approx(0.0434 * 9.81, abs=1e-6)
    for frame, data in zip(full, states, strict=True):
        _state(frame, data)
    _command(full[1], brake[0])
    _command(full[2], states[-1])
    _command(early[1], states[1])
    assert not np.allclose(full[1, :4], early[1, :4])
    np.testing.assert_array_equal(full[1, 4:], early[1, 4:])
    times = [0, 0.248, 0.25, 0.252, 0.258, 0.26, 0.5]
    frames = np.asarray(replay.read([row], [times])[0])
    np.testing.assert_array_equal(frames[[0, 2, -1]], full)
    _command(frames[1], states[1])
    _command(frames[4], brake[0])
    _command(frames[5], brake[5])
    _state(frames[3], brake[0])
    _state(frames[5], brake[4])


def test_fractional_collision(reference: tuple) -> None:
    """A collision 37.5% into the sixth tick uses that tick's new command and partial state."""
    replay, source, _, brake = reference
    row = deepcopy(source)
    fraction = 0.375
    row["commands"][-1].update(collision_tick=6, collision_tick_fraction=fraction)
    elapsed = 0.25 + (5 + fraction) / 500
    row.update(termination="collision", elapsed_s=elapsed)
    poses = []
    for data in brake[-2:]:
        s = data.states
        yaw = Rotation.from_quat(np.asarray(s.quat[0, 0])).as_euler("xyz")[2]
        poses.append(np.r_[np.asarray(s.pos[0, 0]), yaw])
    row["poses"][-1] = ((1 - fraction) * poses[0] + fraction * poses[1]).tolist()
    frames = np.asarray(replay.read([row], [[0, 0.25, 0.26, elapsed]])[0])
    np.testing.assert_array_equal(frames[-1], replay.read([row])[0][-1])
    _state(frames[-2], brake[-2])
    _state(frames[-1], brake[-2], brake[-1], fraction)
    _command(frames[-1], brake[-1])


def test_mismatch(reference: tuple) -> None:
    """A changed flight log or video timeline cannot silently acquire a plausible HUD."""
    replay, row, _, _ = reference
    bad = deepcopy(row)
    bad["poses"][-1][0] += 0.01
    with pytest.raises(ValueError, match="Pose drift"):
        replay.read([bad])
    with pytest.raises(ValueError, match="Timeline drift"):
        replay.read([dict(row, elapsed_s=0.498)])
    with pytest.raises(ValueError, match="Collision log disagreement"):
        replay.read([dict(row, termination="collision")])
    with pytest.raises(ValueError, match="Changed movie duration"):
        replay.read([row], [[0, 0.25, 0.498]])
    with pytest.raises(ValueError, match="Invalid impact time"):
        bad["commands"][-1].update(collision_tick=2, collision_tick_fraction=1.1)
        replay.read([dict(bad, termination="collision")])


def test_movie_time(reference: tuple) -> None:
    """A half-second command sequence occupies 24 frame intervals at 48 fps."""
    from types import SimpleNamespace

    from aer.field.movie import FPS, _trace

    _, row, _, _ = reference
    flight = Flight("cpu")
    flight.reset(row["poses"][0])
    path = np.vstack(
        [row["poses"][0], *(flight.step(c["issued_action3"]) for c in row["commands"])]
    )
    length = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()
    mesh = SimpleNamespace(first_collision=lambda _: None)
    poses, times, distances = _trace(dict(row, path_length_m=length), mesh, flight)
    assert FPS == 48 and len(times) == 25
    np.testing.assert_allclose(times, np.arange(25) / FPS, atol=0.001001, rtol=0)
    np.testing.assert_array_equal(times[::12], [0, 0.25, 0.5])
    np.testing.assert_allclose(poses[::12], row["poses"], atol=3e-5)
    assert distances[-1] == pytest.approx(length, abs=1e-5)


def test_camera_mount() -> None:
    """The optical center and frame remain fixed relative to a banking quadrotor."""
    from scale_nav.geometry import H_TO_CF, benchmark_camera

    from aer.field.movie import _rigid_camera

    task = dict(cam_pitch_deg=12, cam_forward_m=0.08, start_quat_wxyz=[1, 0, 0, 0])
    floor = -0.13
    poses = np.array([[1, 2, 0.4, 0.3], [1.05, 2, 0.41, -0.2], [1.1, 2.01, 0.4, 1.9]])
    samples = np.zeros((3, 21))
    samples[1:, 4:6] = [[12, -20], [-8, 5]]
    origin, axes = _rigid_camera(task, poses, samples, floor)
    world = poses + [0, 0, floor, 0]
    expected, frame = benchmark_camera(
        world[0], task["cam_pitch_deg"], task["cam_forward_m"], task["start_quat_wxyz"]
    )
    np.testing.assert_allclose(origin[0], expected)
    np.testing.assert_allclose(axes[0], frame, atol=1e-12)
    body = Rotation.from_euler("xyz", np.c_[np.deg2rad(samples[:, 4:6]), poses[:, 3]])
    offset = body.inv().apply(origin @ H_TO_CF.T - world[:, :3])
    camera = body.inv().as_matrix() @ H_TO_CF @ axes
    np.testing.assert_allclose(offset[1:] - offset[0], 0, atol=1e-12)
    np.testing.assert_allclose(camera[1:] - camera[0], 0, atol=1e-12)


def test_collision_clock() -> None:
    """The nearest whole tick to 2/48 s would be after a 41.8 ms impact."""
    from aer.field.movie import _frame_clock

    ticks, times = _frame_clock(0.0418, 21, 500)
    np.testing.assert_array_equal(ticks, [0, 10, 20, 21])
    np.testing.assert_allclose(times, [0.0, 0.02, 0.04, 0.0418])
    assert np.all(np.diff(times) > 0)
