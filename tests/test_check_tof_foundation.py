"""Unit checks for demonstration-only controller diagnostics."""

from types import SimpleNamespace

import numpy as np
import pytest

from scale_nav.geometry import advance
from scale_nav.waypoint_tracking import track
from scripts.check_tof_foundation import (
    GOAL_M,
    MAX_COMMANDS,
    STALL_WINDOW,
    request,
    select,
    simulate,
    stalled,
    summarize,
)


class FlightStub:
    """Deterministic 125-sample segments to verify scoring separately from physics."""

    def reset(self, pose):
        self.pose = pose.copy()
        return self.pose

    def step(self, action):
        start = self.pose
        self.pose = advance(start, action)
        return np.linspace(start, self.pose, 126)[1:]


class Wall:
    floor_y = 3.0

    def __init__(self, x=np.inf):
        self.x = x

    def contains(self, point):
        return point[0] <= self.x

    def first_collision(self, points):
        indices = np.flatnonzero(points[:, 0] > self.x)
        return int(indices[0]) if len(indices) else None


def path_to(x):
    return np.array([[0, 0, 3.4, 0], [x, 0, 3.4, 0]])


def test_forbid_held_out_even_if_it_appears_in_demos():
    episodes = [SimpleNamespace(scene_id=s) for s in ("seen", "no-mesh", "held-out")]
    assert select(episodes, {"seen", "held-out"}, {"held-out"}) == {"seen": [episodes[0]]}


def test_threshold_is_inclusive_with_no_query_inside():
    result = simulate(path_to(GOAL_M), Wall(), FlightStub())
    assert result["steps"] == 0 and result["termination"] == "reached"
    result = simulate(path_to(1.0), Wall(), FlightStub())
    assert result["steps"] == 2 and result["termination"] == "reached"
    assert result["path_length_m"] == pytest.approx(0.28)


def test_collision_in_same_interval_takes_priority_over_reaching():
    result = simulate(path_to(0.8), Wall(0.1), FlightStub())
    assert result["termination"] == "collision"
    assert 0 < result["collision_tick"] < 125
    assert result["final_distance_m"] == pytest.approx(0.7)
    assert result["closest_legal_distance_m"] == pytest.approx(0.8)


def test_sensor_sees_world_and_planner_sees_only_relative_goal_and_issued_action():
    observations = []
    sensor = SimpleNamespace(
        sense=lambda pose: observations.append(pose.copy()) or np.full((4, 8, 8), 2.0, np.float32)
    )
    path = np.array([[0, 1, 3.4, np.pi / 2], [0.12, 2, 3.4, 0]])

    def planner(ranges, point, base, previous):
        assert ranges.shape == (4, 8, 8)
        np.testing.assert_allclose(point, [1 - 0.18 * (len(observations) - 1), 0.12], atol=1e-6)
        np.testing.assert_allclose(base, track(point))
        np.testing.assert_allclose(previous, [0.18 if len(observations) > 1 else 0, 0, 0])
        return np.array([1.0, 0, 0])

    result = simulate(path, Wall(), FlightStub(), sensor, planner)
    assert result["steps"] == 2
    np.testing.assert_allclose(observations[0], path[0])
    assert result["poses"][0][2] == pytest.approx(0.4)


def test_stall_uses_window_diameter_and_times_out_otherwise():
    poses = np.zeros((STALL_WINDOW + 1, 4))
    assert stalled(poses)
    poses[1, 1] = 0.26
    assert not stalled(poses)
    result = simulate(path_to(100), Wall(), FlightStub())
    assert result["termination"] == "timeout" and result["steps"] == MAX_COMMANDS
    result = simulate(
        path_to(2),
        Wall(),
        FlightStub(),
        SimpleNamespace(sense=lambda _: None),
        lambda *_: [0, 0, 0.2],
    )
    assert result["termination"] == "stalled" and result["steps"] == MAX_COMMANDS


def test_controller_packet_contains_no_world_pose_or_goal_location():
    packets = []
    conn = SimpleNamespace(
        send_bytes=packets.append, recv_bytes=lambda size: np.zeros(3, "<f8").tobytes()
    )
    request(conn, np.full((4, 8, 8), 4.0, np.float32), [1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0])
    values = np.frombuffer(packets[0], dtype="<f8")
    assert values.size == 264
    np.testing.assert_array_equal(values[256:], np.arange(1, 9))


def test_split_and_visibility_reports():
    a = simulate(path_to(1), Wall(), FlightStub())
    b = simulate(path_to(1), Wall(0.1), FlightStub())
    report = summarize(
        [
            dict(a, scene="a", split="train", line_blocked=False),
            dict(b, scene="b", split="val", line_blocked=True),
        ]
    )
    assert report["all"]["collision_fraction"] == 0.5
    assert report["train"]["reached"] == report["clear"]["reached"] == 1
    assert report["val"]["collision"] == report["blocked"]["collision"] == 1


def test_paired_counts_require_same_start_and_goal():
    from scripts.check_tof_foundation import paired

    a = dict(
        simulate(path_to(1), Wall(), FlightStub()),
        episode="1",
        scene="a",
        split="train",
        line_blocked=False,
    )
    b = dict(a, termination="collision")
    assert paired([a], [b])["reached"]["collision"] == 1
    with pytest.raises(ValueError):
        paired([a], [dict(b, goal_xy_m=[1.0, 2.0])])
    with pytest.raises(ValueError):
        paired([a], [])
