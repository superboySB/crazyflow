"""Contract tests for the flight model, collisions, tactics and scoring."""

import jax
import jax.numpy as j
import numpy as np

from hcsp import evaluate, game, league, plant, policy, rules


def test_symmetric_launch_and_serve_constraints():
    p = plant.load_vehicle()
    state, domain, rest = game.reset(p, jax.random.key(23), 256, game.CASES["central"])
    idx = np.arange(256)
    assert set(np.asarray(state.player)) == {0, 3}
    assert np.all(np.abs(state.b[:, 0]) == 6.0)
    assert np.all(np.abs(state.b[:, 1]) <= 0.1)
    assert np.all((state.b[:, 2] >= 4.8) & (state.b[:, 2] <= 5.0))
    np.testing.assert_allclose(state.x[idx, state.player, 0], state.b[:, 0])
    assert np.all(state.used.sum(1) == 2)
    assert not np.any(state.used[idx, state.player])
    assert np.all(state.serving)
    assert np.all(domain[..., :2] == 1)
    assert np.all(rest == policy.RESTITUTION)


def test_equal_opposite_recoil_and_crossed_disk():
    p = plant.load_vehicle()
    state, domain, rest = game.reset(p, jax.random.key(42), 2, game.CASES["central"])
    x = state.x.at[..., 7:13].set(0.0).at[..., 3:7].set(j.array([0.0, 0.0, 0.0, 1.0]))
    b0 = x[:, 0, :3] + j.array([[0.0, 0.0, 0.19], [0.21, 0.0, 0.19]])
    b1 = b0 - j.array([0.0, 0.0, 0.08])
    v0 = j.array([[0.0, 0.0, -8.0], [0.0, 0.0, -8.0]])
    out, b, v, hit, off = game.collide(p, x, b0, x, b1, v0, state.cooldown, domain, rest)
    assert hit[0, 0] and not hit[1].any() and not off.any()
    assert v[0, 2] > 0.0 and v[1, 2] < 0.0
    assert b[0, 2] > b1[0, 2]
    delta = p["mass"] * (out[..., 7:10] - x[..., 7:10]).sum(1)
    np.testing.assert_allclose(delta + policy.BALL_MASS * (v - v0), 0.0, atol=1e-7)


def test_ground_and_net_thresholds():
    pos = game.HOME[None].repeat(4, axis=0)
    b = j.array([[0.29, 0.0, 2.42], [0.3, 0.0, 2.42], [6.0, 0.0, 0.29], [4.0, 0.0, 0.29]])
    flags = j.zeros((4, 6), bool)
    near, far, both = rules.winner(pos, flags, flags, b, j.array([True, True, True, True]))
    np.testing.assert_array_equal(near, [True, False, True, False])
    np.testing.assert_array_equal(far, [False, False, False, True])
    assert not both.any()


def test_statistics_stop_at_first_whistle():
    e = np.zeros((11, 2, 6), np.int32)
    e[..., 0] = -1
    e[:7, 0, 0] = [0, 3, 4, 5, 0, 1, 2]
    e[:7, 1, 0] = [3, 0, 1, 2, 3, 4, 5]
    e[[0, 3, 6], :, 1] = 1
    e[3, 1, 3] = 1
    e[3, 1, 5] = 2
    e[9, 1, 2] = 1
    e[9, 1, 5] = 3
    metrics, (end, hits, results, both) = evaluate.stats(e, np.array([False, True]))
    np.testing.assert_array_equal(end, [10, 3])
    np.testing.assert_array_equal(hits, [7, 3])
    np.testing.assert_array_equal(results, [0, -1])
    np.testing.assert_array_equal(both, [True, False])
    assert metrics["both_crossed"] == 1
    assert metrics["serve_crossed"] == 2


def test_nash_and_ballistic_target():
    table = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
    np.testing.assert_allclose(league.equilibrium(table), np.ones(3) / 3)
    p = plant.load_vehicle()
    strike = j.array([[2.0, 1.5, 2.8]])
    target = j.array([[-5.0, -2.0, 0.2]])
    incoming = j.array([[0.0, -2.4, -6.4]])
    t = 1.04
    goal = policy.impact(p, strike, incoming, target, t)
    n = goal[..., 3:6]
    dv = (1 + policy.RESTITUTION) * (goal[..., 6:] - policy.dot(n, incoming)) * n
    outgoing = incoming + dv / (1 + policy.BALL_MASS / p["mass"])
    np.testing.assert_allclose(strike + outgoing * t + policy.G * t * t / 2, target, atol=3e-6)


def test_rotors_and_actuation():
    p = plant.load_vehicle()
    zeros = j.zeros((2, 3))
    x = plant.initialize(p, zeros, zeros, zeros, zeros)
    domain = j.array([[1.0, 1.0, 0.0, 0.0, 0.0], [1.1, 1.0, 0.0, 0.0, 0.0]])
    u = j.array([[0.0, 0.0, 1.0, 9.81], [0.0, 0.0, 1.0, 9.81]])
    y = jax.jit(plant.advance)(p, domain, x, u)
    assert abs(y[0, 9]) < 1e-5
    assert y[1, 9] < 0
    assert y[0, 13] > 10000
    assert abs(j.linalg.norm(y[0, 3:7]) - 1) < 1e-6
