"""Checks on the physical pipeline, credit assignment and sampling protocol."""

from pathlib import Path

import jax
import jax.numpy as j
from numpy.testing import assert_allclose

from crazyflow.control import Control
from crazyflow.sim import Sim
from ma_swarm import evaluate, model, network, plant, task, train
from peibiao_assets.swarm_planning import BLOCKED, GOALS, STARTS, xy

ROOT = Path("docs/ma_swarm/release")


def test_map():
    s = task.scene(jax.random.key(2), 1, "nominal")
    assert_allclose(s.start[0], [xy(x) for x in STARTS])
    assert_allclose(s.goals[0], [xy(x) for x in GOALS])
    assert_allclose(s.boxes[0], [xy(x) for x in sorted(BLOCKED)])
    assert (
        len(set(train.SEEDS + (train.VALID_KEY, evaluate.TEST_KEY, evaluate.MODEL_KEY)))
        == len(train.SEEDS) + 3
    )


def test_simulator_step():
    s = task.scene(jax.random.key(1), 1)
    sim = Sim(n_drones=4, control=Control.state, dynamics="first_principles")
    try:
        d = plant.initial(s.start, s.wind)
        sim.data = sim.data.replace(states=d.states)
        for val in (0.43, -0.23):
            u = j.full((1, 4, 2), val)
            sim.state_control(plant.command(d, u))
            sim.step(100)
            d = plant.step(d, u)
            assert_allclose(d.states.pos, sim.data.states.pos, atol=5e-6)
            assert_allclose(d.states.quat, sim.data.states.quat, atol=5e-6)
            assert_allclose(d.states.rotor_vel, sim.data.states.rotor_vel, atol=0.2)
    finally:
        sim.close()


def test_actor_permutation_and_team_reward():
    s = task.scene(jax.random.key(102), 6)
    x = j.pad(s.start, ((0, 0), (0, 0), (0, 10)))
    v = j.zeros_like(s.start)
    order = j.array([2, 3, 0, 1])
    swapped = s._replace(start=s.start[:, order], goals=s.goals[:, order], wind=s.wind[:, order])
    obs = task.observe(x, v, s)
    y = task.observe(x[:, order], v, swapped)
    assert_allclose(y, obs[:, order], atol=1.0e-6)
    a = task.reward(s.start, s.start + 0.3, v, v, s)
    b = task.reward(swapped.start, swapped.start + 0.3, v, v, swapped)
    assert a.shape == (6,)
    assert_allclose(a, b, atol=1.0e-6)


def test_margins_are_signed():
    s = task.scene(jax.random.key(123), 1, "nominal")
    start = j.concatenate([s.start, j.ones((1, 4, 1))], -1)
    assert (task.margins(start, s) > 0).all()
    assert task.margins(start.at[:, 0, :].set(start[:, 2]), s)[0, 0] < 0
    assert task.margins(start.at[:, 0, :2].set(j.array([0.27, 0.0])), s)[0, 1] < 0
    assert task.margins(start.at[:, 0, :2].set(j.array([0.29, 0.0])), s)[0, 1] > 0
    assert task.margins(start.at[:, 1, 0].set(2.71), s)[0, 2] < 0
    assert task.margins(start.at[:, 0, 2].set(0.69), s)[0, 3] < 0


def test_gae_and_ppo():
    v = j.array([[0.4], [0.7], [1.2]])
    r = j.array([[2.0], [-0.4], [0.3]])
    a = train.gae(r, v)
    assert_allclose(a[-1], r[-1] - v[-1])
    assert_allclose(a[0], r[0] + task.GAMMA * v[1] - v[0] + task.GAMMA * 0.95 * a[1])
    pi = train.make_net(jax.random.key(2))
    obs = j.zeros((2, 4, 14))
    mu = network.apply(pi, obs)
    loss = train.surrogate(pi, 0.3, obs, mu, mu + 0.2, j.array([1.0, 0.5]))
    assert_allclose(loss, -0.75, atol=1.0e-6)


def test_gradient_through_other_vehicle():
    # Agent 0's command changes the next observation (and action) of agent 1.
    net = network.load(ROOT / "model/best.npz")
    pi = train.make_net(jax.random.key(22))
    s = task.scene(jax.random.key(102), 1)
    p = s.start.at[:, 1, :].set(s.start[:, 0, :] + j.array([0.43, 0.32]))
    x = j.pad(p, ((0, 0), (0, 0), (0, 10)))

    def other(a):
        u = j.zeros_like(p).at[:, 0, 0].set(a)
        y = model.model_step(net, x, u, s.wind)
        return network.apply(pi, task.observe(y, u, s))[0, 1, 0]

    g = jax.grad(other)(0.2)
    assert abs(g) > 1.0e-7
    assert_allclose(g, (other(0.205) - other(0.195)) / 0.01, rtol=0.03, atol=1.0e-6)


def test_imagined_paths_match_and_differentiate():
    net = network.load(ROOT / "model/best.npz")
    pi = train.make_net(jax.random.key(33))
    s = task.scene(jax.random.key(403), 2)
    u = j.zeros((model.H, 2, 4, 2))
    same = task.imagine(pi, net, s, u, ppo=True)[-1]
    r = task.imagine(pi, net, s, u)
    assert_allclose(r, same, atol=5.0e-5)

    def loss(e):
        return task.imagine(pi, net, s, e)[-1].sum()

    grad = jax.grad(loss)(u)
    assert j.isfinite(grad).all()
    assert j.linalg.norm(grad[0]) > 1.0e-7


def test_paired_statistics():
    result = evaluate.paired([1] * 5, [0] * 5)
    assert_allclose(result["two_sided_sign_flip"], 0.0625)
    assert_allclose(result["mean"], 1.0)
    assert_allclose(evaluate.paired([1, 1], [1, 1])["two_sided_sign_flip"], 1.0)


def test_validation_batch_matches_individual_flights():
    # Each seed must own a scene axis. Closing over one shared scene can give
    # different GPU results inside the nested scans.
    scenes = train.validation_batch(5, 128)
    assert scenes.wind.shape == (5, 128, 4, 2)
    for leaf in jax.tree.leaves(scenes):
        assert_allclose(leaf[0], leaf[4], rtol=0, atol=0)
    keys = jax.vmap(jax.random.key)(j.array(train.SEEDS))
    nets = jax.vmap(train.make_net)(keys)
    single = jax.jit(task.evaluate)
    batched = train.validate(nets, scenes)
    for index in (0, 4):
        actor, scene = jax.tree.map(lambda a: a[index], (nets, scenes))
        point = single(actor, scene)
        for name in ("reward", "travel"):
            assert_allclose(batched[name][index], point[name].mean(), atol=0.005)
