"""Flight, event timing, on-policy learning and two-agent transition checks."""

import jax
import jax.numpy as j
import numpy as np
import pytest

from volley import contact, evaluate, imagine, plant, policy, ppo, rally, rules


@pytest.fixture(scope="module")
def vehicle():
    return plant.load_vehicle()


def test_rpm_state_and_mass(vehicle):
    z = j.zeros((2, 3))
    x = plant.initialize(vehicle, z, z, z, z)
    domain = j.array([[1.0, 1.0, 0.0, 0.0, 0.0], [1.1, 1.0, 0.0, 0.0, 0.0]])
    y = jax.jit(plant.advance)(
        vehicle, domain, x, j.array([[0.0, 0.0, 1.0, 9.81], [0.0, 0.0, 1.0, 9.81]])
    )
    assert x.shape == (2, 17) and y[0, 13] > 10000
    assert abs(y[0, 9]) < 1e-5 and y[1, 9] < 0
    np.testing.assert_allclose(j.linalg.norm(y[:, 3:7], axis=-1), 1.0, atol=1e-6)


def test_impulse_conserves_momentum_and_respects_disk_radius(vehicle):
    state, world = rally.reset("juggle", vehicle, jax.random.key(1), 2, rally.LEVELS["nominal"], 0)
    x = state.x.at[..., 3:7].set(j.array([0.0, 0.0, 0.0, 1.0]))
    b0 = x[:, 0, :3] + j.array([[0.0, 0.0, 0.19], [0.21, 0.0, 0.19]])
    b1 = b0 - j.array([0.0, 0.0, 0.08])
    v0 = j.array([[0.0, 0.0, -8.0], [0.0, 0.0, -8.0]])
    out, b, v, hit, off = contact.collide(
        vehicle, x, b0, x, b1, v0, state.cooldown, world.domain, world.restitution
    )
    assert hit[0, 0] and not hit[1].any() and not off.any()
    assert v[0, 2] > 0.0 and b[0, 2] > b1[0, 2]
    np.testing.assert_array_equal(v0[1], v[1])
    change = vehicle["mass"] * (out[..., 7:10] - x[..., 7:10]).sum(1)
    np.testing.assert_allclose(change + policy.BALL_MASS * (v - v0), 0.0, atol=1e-7)


@pytest.mark.parametrize("task", rules.ANCHORS)
def test_upstream_initial_conditions_and_balanced_side(vehicle, task):
    state, w = rally.reset(task, vehicle, jax.random.key(290), 128, rally.LEVELS["nominal"], 4)
    diff = state.x[..., :3] - rules.ANCHORS[task]
    limit = 0.1 if task == "duel" else 0.5
    assert float(abs(diff).max()) < limit
    np.testing.assert_allclose(
        state.ball[:, 2] - state.x[:, 0, 2], 1.5 if task == "duel" else 2.0, atol=1e-6
    )
    np.testing.assert_allclose(state.ball[:, :2], state.x[:, 0, :2])
    assert state.x[..., 7:13].sum() == 0.0 and state.count.sum() == 0
    if task == "duel":
        np.testing.assert_array_equal(np.bincount(2 * w.learner + w.opponent), [32] * 4)
    assert state.pending.all()


def test_juggle_crossing_must_be_strictly_above_four():
    n = 5
    ball = j.array(
        [[4.5, 0.0, 4.0], [4.5, 0.1, 4.01], [4.5, 0.11, 4.1], [4.5, 0.0, 5.0], [4.5, 0.0, 5.0]]
    )
    hits = j.zeros((n, 2), bool).at[4, 1].set(True)
    outcome = rules.score(
        "juggle",
        j.tile(rules.ANCHORS["juggle"], (n, 1, 1)),
        ball,
        ball * 0.0,
        ball,
        hits,
        hits & False,
        j.zeros(n, j.int32),
        j.array([10, 10, 10, 6, 10]),
    )
    np.testing.assert_array_equal(outcome.high, [False, True, False, False, True])
    np.testing.assert_array_equal(outcome.done, [False, False, False, False, True])


def test_attack_requires_two_legal_contacts_and_target_radius():
    n = 4
    ball = j.array([[-4.5, 0.0, 0.19], [-4.5, 0.0, 0.19], [-3.5, 0.0, 0.19], [-4.5, 0.0, 0.2]])
    hits = j.zeros((n, 2), bool)
    result = rules.score(
        "attack",
        j.tile(rules.ANCHORS["attack"], (n, 1, 1)),
        ball,
        ball * 0.0,
        ball,
        hits,
        hits,
        j.array([1, 2, 2, 2]),
        100,
    )
    np.testing.assert_array_equal(result.in_target, [False, True, False, False])
    np.testing.assert_array_equal(result.done, [True, True, True, False])


def test_gae_and_compression_keep_terminal_reward_once():
    valid = j.array([[False], [True], [False], [True], [False]])
    reward = j.arange(1, 6, dtype=float)[:, None]
    dummy = j.ones((5, 1, 2))
    batch = rally.compress((dummy, dummy, dummy, dummy, valid, reward))
    np.testing.assert_allclose(batch.reward[:3, 0], [5.0, 9.0, 0.0])
    assert batch.valid.sum() == 2
    adv, ret = ppo.gae(batch.reward, batch.valid, j.zeros_like(batch.reward), 1.0)
    np.testing.assert_allclose(adv[:3, 0], [14.0, 9.0, 0.0])
    np.testing.assert_array_equal(ret, adv)


def test_first_terminal_and_no_further_rewards(vehicle):
    low = ppo.load("release/skill/best.npz")
    params = evaluate.init_actor(22)

    @jax.jit
    def roll(actor):
        return rally.play(
            "attack",
            vehicle,
            low,
            actor,
            actor,
            jax.random.key(716),
            16,
            rally.LEVELS["breeze"],
            0.2,
            0,
            440,
            record=True,
        )

    s, w, batch, trace = roll(params)
    first = j.argmax(trace[-1][..., 5] > 0, axis=0)
    assert (~s.alive).all()
    np.testing.assert_array_equal(first + 1, s.duration)
    np.testing.assert_allclose(batch.reward.sum(0), s.pay[:, 0], atol=1e-5)
    assert (batch.valid.sum(0) <= 2).all()
    assert j.all(j.isfinite(batch.observation))


def test_two_agent_model_and_interaction_gradient(vehicle):
    low = ppo.load("release/skill/best.npz")
    actor = evaluate.init_actor(43)
    net = ppo.init(jax.random.key(29), imagine.WIDTH, imagine.OUTPUT, hidden=128, gain=0.45)
    trial = jax.jit(lambda a: imagine.collect(vehicle, low, a, jax.random.key(118), 16, 400, 0.1))(
        actor
    )
    eps = j.zeros_like(trial.actions)

    def objective(e, cut):
        return imagine.imagine(net, actor, trial.start, trial.domain, e, detach=cut).sum()

    a, g = jax.value_and_grad(objective)(eps, False)
    b, h = jax.value_and_grad(objective)(eps, True)
    np.testing.assert_allclose(a, b, atol=1e-6)
    assert np.linalg.norm(g[:, 0] - h[:, 0]) > 1e-4
    np.testing.assert_allclose(g[:, 1], h[:, 1], atol=1e-6)
    assert np.linalg.norm(g[:, 1]) > 1e-3
    assert j.isfinite(imagine.loss(net, trial))
    start = trial.start
    perturbed = start.at[:, 9].add(2.0)
    out = imagine.apply(net, start, eps[:, 0], trial.domain)
    other = imagine.apply(net, perturbed, eps[:, 0], trial.domain)
    np.testing.assert_array_equal(out[:, 0], other[:, 0])
    assert np.linalg.norm(out[:, 1] - other[:, 1]) > 0.0


def test_opening_actor_affects_only_first_decision(vehicle):
    s, w = rally.reset("juggle", vehicle, jax.random.key(9), 4, rally.LEVELS["breeze"], 0)
    count = j.array([0, 1, 2, 3])
    s = s._replace(count=count)
    actor = evaluate.init_actor(22)
    first = evaluate.init_actor(31)
    low = ppo.load("release/skill/best.npz")
    court = ppo.load("release/court/best.npz")
    eps = j.full((4, 4), 0.2)
    opened, info = rally.decide("juggle", vehicle, w, s, actor, actor, eps, eps, (first, court))
    baseline, normal = rally.decide("juggle", vehicle, w, s, actor, actor, eps * 0, eps)
    starter, start = rally.decide("juggle", vehicle, w, s, first, first, eps, eps)
    np.testing.assert_array_equal(opened.goal[1:], baseline.goal[1:])
    np.testing.assert_array_equal(info[2][1:], normal[2][1:])
    np.testing.assert_array_equal(info[2][:1], start[2][:1])
    np.testing.assert_array_equal(opened.goal[:1], starter.goal[:1])
    hold = j.zeros((4, 3))
    _, combo = rally.act("juggle", vehicle, low, opened, 0, hold, (first, court))
    _, regular = rally.act("juggle", vehicle, low, opened, 0, hold)
    _, backup = rally.act("juggle", vehicle, court, opened, 0, hold)
    np.testing.assert_allclose(combo[1:], regular[1:], atol=1e-6)
    np.testing.assert_allclose(combo[:1], backup[:1], atol=1e-6)
    assert np.linalg.norm(combo[:1] - regular[:1]) > 1e-4
