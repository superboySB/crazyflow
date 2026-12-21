"""Check update timing, reference frames, and matched rollout wiring without a trained network."""

import numpy as np
import pytest

from scale_nav.reacquire import MODES, observe, range_blend
from scale_nav.refocus import RULES, update
from scale_nav.waypoint_tracking import bounded_waypoint
from scripts.refocus_suite import bindings


def test_uninterrupted_approach_reproduces_legacy_tracker():
    x = y = z = None
    previous = np.zeros(3)
    rng = np.random.default_rng(231)
    yaw = 0.0
    for i in range(32):
        motion = rng.uniform([-0.03, -0.06, -0.2], [0.14, 0.06, 0.2], 3) if i else np.zeros(3)
        yaw += motion[2]
        raw = rng.normal([2.0, 0.0], 0.75, size=2)
        x, reference, stop = bounded_waypoint(x, motion, yaw, raw, "sector")
        y, point, allowed = update(y, motion, yaw, raw, RULES["legacy"])
        z, target, aim, ok = observe(
            z, motion, yaw, raw, MODES["slide"], previous, np.ones((4, 8, 8))
        )
        np.testing.assert_allclose(point, reference, atol=1e-10)
        np.testing.assert_allclose(target, reference, atol=1e-10)
        np.testing.assert_array_equal(aim, target)
        assert stop == allowed == ok and not z.active
        previous = z.base


def test_intervention_then_reacquire_when_facing_target_after_two_free_steps():
    zero = np.zeros(3)

    def step(old, x, previous):
        return observe(
            old, zero, 0, np.array([x, 0.0]), MODES["refresh"], previous, np.ones((4, 8, 8))
        )[0]

    state = step(None, 2.0, zero)
    state = step(state, 2.0, np.array([0.0, -0.06, 0.23]))
    assert state.active and state.free == 0 and state.goal[0] == pytest.approx(3.4)
    state = step(state, 4.0, state.base)
    assert state.goal[0] == pytest.approx(3.4 + 0.025 * 0.6)
    next_state = step(state, 4.0, state.base)
    assert next_state.goal[0] == pytest.approx(0.7 * state.goal[0] + 0.3 * 4)
    assert state.free == 1 and next_state.free == 2


@pytest.mark.parametrize("side", [-1, 1])
def test_subgoal_is_temporary_and_does_not_replace_semantic_endpoint(side):
    ranges = np.ones((4, 8, 8))
    ranges[1 if side == 1 else 3] = 3
    zero = np.zeros(3)
    visual = np.array([3.4, 0.0])
    rule = MODES["slide"]
    state, _, _, _ = observe(None, zero, 0, visual, rule, zero, ranges)
    for k in range(6):
        state, goal, aim, can_stop = observe(
            state, zero, 0, visual, rule, np.array([0, 0.06 * (-1) ** k, 0]), ranges
        )
        assert not can_stop
        np.testing.assert_allclose(goal, visual)
        if k < 5:
            np.testing.assert_allclose(aim, goal)
    assert state.countdown == 8 and np.sign(aim[1]) == side
    subgoal = state.bypass.copy()
    for j in range(8):
        state, goal, aim, _ = observe(state, zero, 0, visual, rule, state.base, ranges)
        np.testing.assert_allclose(goal, visual)
        np.testing.assert_allclose(aim, subgoal if j < 7 else goal)
    assert state.countdown == 0


def test_service_order_and_bad_trials():
    ports = bindings(["gej=event", "gsj=slide"], 24800)
    assert ports[3] == ("gsj1", "slide", 1, 24803) and ports[-1] == ("gsj2", "slide", 2, 24805)
    for specs in [["bad=missing"], ["dup=slide", "dup=legacy"], ["../bad=event"]]:
        with pytest.raises(ValueError):
            bindings(specs, 24800)
    with pytest.raises(ValueError):
        bindings(["a=event"], 65534)


@pytest.mark.parametrize("mode", ["slide", "release", "handoff"])
def test_range_lower_bound_only_relaxes_after_clearance(mode):
    last = np.zeros(3)
    ranges = np.ones((4, 8, 8))
    rule = MODES[mode]

    def step(state, move, issued):
        return observe(state, np.array([move, 0, 0]), 0, np.array([1.0, 0]), rule, issued, ranges)[
            0
        ]

    state = step(None, 0, last)
    for _ in range(15):
        state = step(state, 0.11, np.array([0.11, 0, 0]))
    assert state.active and not state.released and state.free == 0
    state = step(state, 0.10, state.base)
    assert state.free == 1 and not state.released
    state = step(state, 0.10, state.base)
    assert state.released == (mode != "slide")
    if mode == "handoff":
        np.testing.assert_allclose(state.goal, state.shadow)
    elif mode == "release":
        assert state.shadow[0] < state.goal[0] < 3.4
    else:
        assert state.goal[0] == pytest.approx(3.4)


def test_separate_range_keeps_fast_bearing_and_slow_distance():
    prior = np.array([1.0, 0.0])
    obs = np.array([0.0, 3.0])
    merged = range_blend(prior, obs, 0.30)
    assert np.linalg.norm(merged) == pytest.approx(1.16)
    assert merged[1] / merged[0] == pytest.approx(0.9 / 0.7)
    np.testing.assert_array_equal(range_blend(prior, -prior, 0.5), prior)
