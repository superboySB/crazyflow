"""CPU checks using the same controller, ray directions and 500 Hz swept collision test."""

import numpy as np
import pytest
import shapely as sh
from shapely.affinity import rotate

from aer_pear.control import ADVANCE_M, MARGIN_M, Motion, ranges
from scale_nav.clearance import ClearanceSensor
from scale_nav.flight import Flight
from scale_nav.geometry import realized
from scale_nav.navmesh import NavMesh
from scale_nav.rollout import LIMITS, xz
from scale_nav.tof import BODY_RAYS

_DEGREES = (0, -60, -36, -18, 0, 18, 36, 60, -60, 60)
_START = [0, 0, 0.35, 0.0]


@pytest.fixture(scope="module")
def flight():
    return Flight("cpu")


def _room(area):
    # Use an analytic test polygon instead of loading a Habitat file.
    mesh = object.__new__(NavMesh)
    mesh.area = area
    sh.prepare(area)
    return mesh, ClearanceSensor(mesh)


def _fly(flight, pose, sensor, code, guard=True):
    block = Motion(code, guard=guard)
    path = [pose[None]]
    while (cmd := block.command(sensor.sense(pose))) is not None:
        assert block.ticks < 14 and np.all(np.abs(cmd) <= LIMITS)
        segment = flight.step(cmd)
        block.observe(realized(pose, segment[-1]))
        path.append(segment)
        pose = segment[-1]
    trace = np.concatenate(path)
    assert len(trace) == 125 * block.ticks + 1
    return block, trace


def test_ranges():
    # The vertical rows are slanted. Verify F/R/B/L, miss handling and units.
    _, sensor = _room(sh.box(-1.1, -1.2, 0.7, 0.9))
    dirs = BODY_RAYS[0, 0, :, :2].astype(float)
    cos = np.max(dirs[:, 0] / np.linalg.norm(dirs, axis=-1))
    np.testing.assert_allclose(ranges(sensor.sense(_START)) * cos, [0.7, 0.9, 1.1, 1.2], atol=1e-6)
    np.testing.assert_array_equal(ranges(np.full((4, 8, 8), 4.0)), [4] * 4)
    for invalid in [np.zeros((4, 8)), np.full((4, 8, 8), np.nan)]:
        with pytest.raises(ValueError):
            ranges(invalid)


def test_order():
    with pytest.raises(ValueError):
        Motion(10)
    block = Motion(4)
    with pytest.raises(RuntimeError):
        block.observe(np.zeros(3))
    tof = np.full((4, 8, 8), 4.0)
    assert Motion(0).command(tof) is None
    assert block.command(tof) is not None
    with pytest.raises(RuntimeError):
        block.command(tof)
    block.observe(np.array([0.04, 0.0, 0.03]))
    assert block.progress == pytest.approx(0.04)
    assert block.command(tof)[2] == pytest.approx(-0.03)


def test_all_codes_in_sequence(flight):
    """Carry rotor speed and integrator state across blocks, including yaw wrap."""
    _, sensor = _room(sh.box(-40, -40, 40, 40))
    p = flight.reset([0.0, 0.0, 0.35, 3.1])
    for code in [0, 1, 5, 4, 7, 2, 3, 8, 9, 6]:
        block, path = _fly(flight, p, sensor, code)
        p = path[-1]
        delta = realized(path[0], p)
        theta = np.deg2rad(_DEGREES[code])
        expected = ADVANCE_M if 1 <= code <= 7 else 0.0
        np.testing.assert_allclose(
            delta[:2], expected * np.array([np.cos(theta), np.sin(theta)]), atol=0.01
        )
        assert np.degrees(delta[2]) == pytest.approx(_DEGREES[code], abs=0.02)
        assert block.ticks == [0, 13, 12, 11, 9, 11, 12, 13, 7, 7][code]
        state = flight.sim.data.states
        assert np.linalg.norm(state.vel[0, 0]) < 0.015
        assert np.linalg.norm(state.ang_vel[0, 0]) < 0.025


def test_front_wall(flight):
    for distance in [0.1, 0.25, 0.4, 0.7, 1.0, 1.2]:
        mesh, sensor = _room(sh.box(-4, -4, distance, 4))
        block, path = _fly(flight, flight.reset(_START), sensor, 4)
        assert mesh.first_collision(xz(path)) is None
        assert block.progress == pytest.approx(max(0, distance - MARGIN_M), abs=0.005)
        assert np.linalg.norm(flight.sim.data.states.vel[0, 0]) < 0.015


def test_guard_pair(flight):
    """Fixed procedural dev cases. No labels or obstacle geometry enter Motion."""
    rng = np.random.default_rng(1234)
    box = sh.box(-4, -4, 4, 4)
    hits = [0, 0]
    min_gap = np.inf
    for i in range(210):
        code = int(rng.integers(1, 8))
        d = rng.uniform(0.2, 1.3)
        if i % 3 == 0:
            area = sh.box(-4, -4, d, 4)
            angle = rng.uniform(-60, 60)
        elif i % 3 == 1:
            r = rng.uniform(0.03, 0.22)
            pillar = sh.Point(d + r, rng.uniform(-r - 0.1, r + 0.1)).buffer(r)
            area = box.difference(pillar)
            angle = 0.0
        else:
            width = rng.uniform(0.03, 0.25)
            area = box.difference(sh.box(d, -2, d + width, rng.uniform(-0.2, 0.2)))
            angle = rng.uniform(-3, 3)
        mesh, sensor = _room(rotate(area, _DEGREES[code] + angle, origin=(0, 0)))
        for guarded in (False, True):
            _, path = _fly(flight, flight.reset(_START), sensor, code, guard=guarded)
            hits[int(guarded)] += int(mesh.first_collision(xz(path)) is not None)
            if guarded:
                min_gap = min(min_gap, sh.distance(mesh.area.boundary, sh.linestrings(xz(path))))
                assert np.linalg.norm(flight.sim.data.states.vel[0, 0]) < 0.02
    print(f"210 paired sweeps. Contacts off/on: {hits}. Minimum guarded gap: {min_gap:.4f} m")
    assert hits[0] > 0 and hits[1] == 0 and min_gap > 0.10
