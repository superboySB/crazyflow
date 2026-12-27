"""Mechanism tests on actions, physical state, windows, and gradient paths."""

import jax
import jax.numpy as j
import numpy as np
from numpy.testing import assert_allclose

from ma_swarm import arena, gradients, mimic, model, task, train, trials
from ma_swarm import network as nn


def test_detached_lambda_targets_and_terminal_mask():
    v = nn.init(jax.random.key(77), (115, 16, 1))
    f = j.zeros((2, 1, 115))
    r = j.array([[1.0], [2.0]])
    end = j.array([3.0])
    last = 2.0 + task.GAMMA * 3
    expected = j.array([[1.0 + task.GAMMA * mimic.LAMBDA * last], [last]])
    value = mimic.targets(v, f, r, end)
    assert_allclose(value, mimic.VALUE_SCALE * expected, atol=1e-6)
    grad = jax.grad(lambda z: mimic.targets(v, f, r, z).sum())(end)
    assert_allclose(grad, 0)
    s = task.scene(jax.random.key(17), 2)
    x = j.pad(s.start, ((0, 0), (0, 0), (0, 10)))

    def endpoint(y):
        return mimic.bootstrap(v, y, s.start * 0, s, j.array([44, 45]))

    endpoint_grad = jax.grad(lambda y: endpoint(y).sum())(x)
    assert endpoint(x)[1] == 0
    assert j.linalg.norm(endpoint_grad[0]) > 1e-6
    assert_allclose(endpoint_grad[1], 0.0)


def test_forward_passes_are_paired_and_actor_uses_same_policy():
    k = jax.random.key(57)
    s, noise, _, _ = arena.inputs(k, 34, 4, 1200)
    pi = train.make_net(k)
    forward = jax.jit(lambda a, b, c: task.fly(a, b, c)[-1])(pi, s, noise)
    path = jax.jit(mimic.collect)(pi, s, noise)
    direct = jax.jit(lambda a, b, c: arena.physical_rewards(a, b, c, False))(pi, s, noise)
    assert path.x.shape == (46, 4, 4, 12)
    assert path.features.shape == (45, 4, 115)
    assert_allclose(forward, path.rewards, atol=5e-4)
    assert_allclose(forward, direct, atol=5e-4)
    assert_allclose(path.x[0, ..., :2], s.start)
    grad = jax.grad(lambda u: mimic.collect(pi, s, u).rewards.sum())(noise)
    assert_allclose(grad, 0.0)


def test_frozen_controls_preserve_states_and_change_gradient_support():
    pi = train.make_net(jax.random.key(71))
    wm = nn.load(trials.ROOT / "models" / str(arena.SEEDS[0]) / "best.npz")
    v = nn.init(jax.random.key(42), (115, 32, 1))
    s, noise, *_ = arena.inputs(jax.random.key(64), 2, 3, 1200)
    r = task.imagine(pi, wm, s, noise)
    for critic, window in [(None, 45), (None, 10), (v, 10)]:
        _, (rew, _, tail) = mimic.chunks(pi, wm, critic, s, noise, window)
        assert_allclose(r, rew, atol=1e-5)
        if critic is None:
            assert_allclose(tail, 0)
        else:
            observed = np.flatnonzero(np.any(tail, axis=1))
            np.testing.assert_array_equal(observed, [9, 19, 29, 39])

    def edge(n, w):
        return mimic.chunks(pi, wm, None, s, n, w)[1][0][10].sum()

    full = jax.grad(lambda n: edge(n, 45))(noise)
    cut = jax.grad(lambda n: edge(n, 10))(noise)
    assert j.linalg.norm(full[9]) > 1e-5
    assert_allclose(cut[:10], 0.0)
    assert_allclose(full[10], cut[10], atol=1e-6)
    gradient = jax.grad(lambda n: mimic.chunks(pi, wm, v, s, n, 10)[1][2][9].sum())(noise)
    assert j.linalg.norm(gradient[9]) > 1e-5


def test_online_warmup_fits_only_model_and_critic():
    key = jax.random.key(85)
    scene, noise, _, extra = arena.inputs(key, 1, 4, 20)
    init, advance = mimic.experiment(train.optimizer(0.002, 19), 1, 10, 2)
    state = init(key)
    update = jax.jit(advance)
    first, info = update(state, scene, noise, extra, 1)
    assert info["actor_active"] == 0
    assert_allclose(first[0][0][0], state[0][0][0], atol=0)
    for k in (2, 4):
        assert j.linalg.norm(first[k][0][0] - state[k][0][0]) > 0
    second, info = update(first, scene, noise, extra, 2)
    assert info["actor_active"] == 1
    assert j.linalg.norm(second[0][0][0] - first[0][0][0]) > 0
    assert all(np.isfinite(x).all() for x in info.values())


def test_direct_adjoint_by_symmetric_difference():
    key = jax.random.key(3863)
    pi = train.make_net(key)
    s = task.scene(key, 8, "stress")
    unit = jax.random.normal(key, s.start.shape)
    unit = unit / j.linalg.norm(unit, axis=(1, 2), keepdims=True)
    g, analytic, fd = jax.jit(gradients.probe)(pi, s, unit)
    assert g.shape == (model.H, 8, 4, 2)
    assert np.isfinite(g).all() and np.isfinite(fd).all()
    assert gradients.angle(analytic[None], fd[None])[0] > 0.97


def test_random_phase_cuts_each_flight_independently():
    pi = train.make_net(jax.random.key(77))
    wm = nn.load(trials.ROOT / "models" / str(arena.SEEDS[0]) / "best.npz")
    v = nn.init(jax.random.key(42), (115, 32, 1))
    s, noise, *_ = arena.inputs(jax.random.key(64), 2, 3, 1200)
    phase = j.array([0, 1, 5])
    _, (r, _, tail) = mimic.chunks(pi, wm, v, s, noise, 10, phase)
    assert_allclose(task.imagine(pi, wm, s, noise), r, atol=1e-5)
    for i, expected in enumerate([[9, 19, 29, 39], [8, 18, 28, 38], [4, 14, 24, 34]]):
        np.testing.assert_array_equal(np.flatnonzero(tail[:, i]), expected)

    # At t=9 only the second trajectory has just passed a boundary.
    def after_edge(n):
        return mimic.chunks(pi, wm, None, s, n, 10, phase)[1][0][9].sum()

    d = jax.grad(after_edge)(noise)
    assert_allclose(d[:9, 1], 0.0)
    assert j.linalg.norm(d[8, 0]) > 1e-5
    assert j.linalg.norm(d[8, 2]) > 1e-5
    assert_allclose(d[:5, 2], 0.0)
    assert j.linalg.norm(d[9, 1]) > 1e-5


def test_forward_mode_initial_orientation_and_reverse_mode_agree():
    from ma_swarm import sensitivity

    key = jax.random.key(3863)
    pi = train.make_net(key)
    s = task.scene(key, 8, "stress")
    directions = sensitivity.directions(s, key)
    zero = j.zeros_like(directions["all"])
    assert_allclose(
        jax.jit(gradients.physical)(pi, s, zero),
        jax.jit(sensitivity.for_forward_mode)(pi, s, zero),
        atol=0.001,
    )
    g = sensitivity.adjoint(pi, s, zero)
    for d in directions.values():
        f = sensitivity.tangent(pi, s, d)
        r = j.sum(g * d, axis=(0, 2, 3))
        assert np.isfinite(f).all()
        assert gradients.angle(r[None], f[None])[0] > 0.999
