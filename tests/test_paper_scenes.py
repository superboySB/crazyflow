"""Invariants of the paired 80 s Ruckig tracking benchmark."""

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from cinema import paper_scenes as gen
from cinema import physics as ph
from cinema.viewer import visibility


def test_paired_densities_and_absolute_episode_ids():
    dense = gen.batch(71, 5, 80, count=20)
    assert dense.ref is None
    assert dense.target.shape == (4001, 5, 3)
    assert dense.initial.shape == (5, 17)
    assert dense.domain.shape == (5, 4)
    assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in dense[1:])
    for n in (0, 5, 10, 15, 20):
        part = gen.batch(71, 2, 80, count=n, offset=2)
        assert part.obstacles.shape == (2, n, 3)
        np.testing.assert_array_equal(part.obstacles, dense.obstacles[2:4, :n])
        np.testing.assert_array_equal(part.initial, dense.initial[2:4])
        np.testing.assert_array_equal(part.target, dense.target[:, 2:4])
        np.testing.assert_array_equal(part.domain, dense.domain[2:4])
    other = gen.batch(72, 5, 80, count=20)
    assert not np.array_equal(dense.target, other.target)
    assert not np.array_equal(dense.obstacles, other.obstacles)


@pytest.mark.parametrize("speed", [4.0, 12.0])
def test_continuous_motion_limits_across_ruckig_segment_joins(speed):
    # Check derivatives before float32 serialization to avoid differencing roundoff.
    xy = gen._subject(np.random.default_rng(2), 4000, speed)[:, :2]
    for order, bound in enumerate((speed, 10.0, 24.0), 1):
        estimate = np.diff(xy, n=order, axis=0) / gen.DT**order
        assert np.linalg.norm(estimate, axis=1).max() <= bound + 1e-5
    assert np.abs(xy).max() <= gen.SAFE_BOX
    assert np.ptp(xy, axis=0).min() > 5.0


def test_stopping_speed_inverts_triangular_and_trapezoidal_deceleration():
    a, j = gen.ACCELERATION / np.sqrt(2), gen.JERK / np.sqrt(2)
    for length in (0.05, a**3 / j**2, 8.0):
        speed = gen._braking_speed(length)
        duration = 2 * np.sqrt(speed / j) if speed < a * a / j else speed / a + a / j
        assert 0.5 * speed * duration == pytest.approx(length)


def test_initial_visibility_obstacle_geometry_and_free_subject_corridor():
    s = gen.batch(904, 8, 80, count=20, stress=2.0)
    x = s.initial
    assert np.max(abs(x[:, :2])) <= 9.5
    np.testing.assert_allclose(np.linalg.norm(x[:, 3:7], axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(x[:, 13:], float(ph.rpm(ph.MASS * 9.81 / 4)), rtol=1e-6)
    assert np.all((x[:, 2] > 0.075) & (x[:, 2] < 2.925))
    assert np.all(np.linalg.norm(x[:, :3] - s.target[0], axis=1) > 0.295)
    np.testing.assert_allclose(s.target[:, :, 2], 1.2)
    np.testing.assert_array_equal(s.obstacles[:, :, 2], 1.0)
    assert np.max(abs(s.obstacles[:, :, :2])) <= 9.0
    for i, obs in enumerate(s.obstacles):
        assert pdist(obs[:, :2]).min() >= 2.0
        assert np.linalg.norm(obs[:, :2] - x[i, :2], axis=1).min() >= 1.15 - 1e-6
        inside, blocked = visibility(x[i : i + 1], s.target[:1, i], obs)
        assert inside[0] and not blocked[0]
    delta = s.target[:, :, None, :2] - s.obstacles[None, :, :, :2]
    assert np.linalg.norm(delta, axis=-1).min() >= 1.25 + 4 * gen.DT / 2 - 1e-6
    # The initial drone offset does not define a protected corridor for the drone.
    fixed = delta + (x[:, :2] - s.target[0, :, :2])[None, :, None, :]
    assert np.any(np.linalg.norm(fixed, axis=-1) <= 1.075)


def test_map_density_does_not_disable_randomization():
    s = gen.batch(107, 12, 30, count=0, speed=4.0, stress=0.0)
    assert np.std(s.initial[:, 0]) > 1.0
    assert np.std(s.target[0, :, 1]) > 1.0
    np.testing.assert_array_equal(s.domain, np.tile([1.0, 0.0, 0.0, 0.0], (12, 1)))
    np.testing.assert_array_equal(s.initial[:, 7:13], 0.0)
    v = np.linalg.norm(np.diff(s.target, axis=0) / gen.DT, axis=-1)
    assert 3.5 < v.max() <= 4.0001


@pytest.mark.parametrize(
    "change",
    [
        {"count": 4},
        {"seconds": 0.021},
        {"episodes": 0},
        {"offset": -1},
        {"speed": 0.0},
        {"speed": float("nan")},
        {"stress": -1.0},
    ],
)
def test_invalid_batches_raise(change):
    kw = dict(seed=1, episodes=2, seconds=30)
    with pytest.raises(ValueError):
        gen.batch(**(kw | change))
