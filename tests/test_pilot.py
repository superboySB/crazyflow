"""Physics, closed-loop causality, and accounting on small batches."""

import jax
import jax.numpy as j
import numpy as np

from pilot import loop, measure, net, plant, task
from pilot.train import gae


def test_latency_and_causality():
    model = plant.setup()
    s = loop.scene(jax.random.key(22), 4, "poly", "nominal")
    state = loop.start(model, s)
    action = j.full((4, 4), 0.2)
    delayed = s._replace(delay=j.full((4,), 2))
    one = loop.transition(model, state, delayed, action)[0]
    two = loop.transition(model, one, delayed, action)[0]
    three = loop.transition(model, two, delayed, action)[0]
    np.testing.assert_allclose(two.x.command, state.x.command, atol=1e-6)
    np.testing.assert_allclose(three.x.command[:, 0], 1.6, atol=1e-6)
    assert np.isfinite(three.x.rpm).all()
    np.testing.assert_allclose(j.linalg.norm(three.x.quat, axis=1), 1.0, atol=1e-6)
    # Privileged physical parameters do not change the action for the same state.
    changed = s._replace(factors=s.factors * 1.1, bias=s.bias + 1.0, delay=delayed.delay)
    for m in task.METHODS:
        a, b = loop.inputs(state, s, m), loop.inputs(state, changed, m)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)


def test_gae_bootstrap_and_failure():
    adv, target = gae(j.ones((2, 1)), j.zeros((2, 1)), j.array([2.0]), j.array([[True], [False]]))
    np.testing.assert_allclose(target[:, 0], [1.0, 2.99], atol=1e-5)
    assert np.isfinite(adv).all()


def test_trajectory_rules():
    for name in task.NAMES:
        ref = loop.scene(jax.random.key(333), 4, name, "nominal").ref
        np.testing.assert_allclose(ref[:, 0, :3], np.tile([0.0, 0.0, 1.0], (4, 1)), atol=1e-6)
        assert np.isfinite(ref).all()
        assert ref.shape == (4, task.LENGTH + 10 * task.STRIDE + 1, 6)


def test_full_horizon_and_penalty():
    model = plant.setup()
    s = loop.scene(jax.random.key(1), 4, "poly", "nominal")
    s = s._replace(ref=s.ref.at[0, :, 2].set(30.0))
    result = jax.jit(lambda s: measure.fly(model, s, None, "ppo"))(s)
    np.testing.assert_allclose(result["error"][0], task.ERROR, rtol=1e-6)
    assert float(result["success"][0]) == 0.0
    assert float(result["reward"][0]) == 0.0
    assert result["error"][1:].mean() < 0.2


def test_actor_round_trip(tmp_path):
    actor = net.init(jax.random.key(72), 8, 4)
    path = tmp_path / "actor.npz"
    net.save(path, "ppo", actor)
    method, loaded = net.load(path)
    assert method == "ppo"
    inputs = j.ones((3, 8))
    np.testing.assert_array_equal(net.predict(actor, inputs), net.predict(loaded, inputs))


def test_internal_model_and_ablation():
    model = plant.setup()
    s = loop.scene(jax.random.key(21), 4, "poly", "nominal")
    x = loop.start(model, s)
    u = j.full((4, 4), 0.12)
    y = loop.transition(model, x, s, u, "imc")[0]
    expected = (y.x.vel - x.x.vel) - task.DT * j.array([0.0, 0.0, 0.84])
    np.testing.assert_allclose(y.feedback[:, 3:6], expected, atol=1e-6)
    assert float(y.feedback[:, :9].std()) > 1e-5
    blank = y._replace(feedback=0 * y.feedback)
    for m in ("plain", "ablate"):
        np.testing.assert_array_equal(loop.inputs(y, s, m)[0], loop.inputs(blank, s, m)[0])
    assert not np.allclose(loop.inputs(y, s, "imc")[0], loop.inputs(blank, s, "imc")[0])


def test_extended_latency_buffer_preserves_policy_inputs():
    model = plant.setup()
    s = loop.scene(jax.random.key(47), 4, "zigzag", "stress")
    short = loop.start(model, s)
    long = loop.start(model, s, 17)
    for k in range(4):
        for a, b in zip(loop.inputs(short, s, "ppo"), loop.inputs(long, s, "ppo"), strict=True):
            np.testing.assert_allclose(a, b, atol=1.0e-7)
        act = j.full((4, 4), k * 0.12)
        short = loop.transition(model, short, s, act)[0]
        long = loop.transition(model, long, s, act)[0]


def test_nominal_prediction_cannot_access_hidden_factors_or_unseen_preview():
    model = plant.setup()
    s = loop.scene(jax.random.key(622), 4, "poly", "stress")
    x = loop.start(model, s, 7)
    hidden = s._replace(
        ref=s.ref.at[:, 9 * task.STRIDE + 1 :].set(200.0),
        factors=s.factors * 2,
        bias=s.bias + 3.0,
        amplitude=-s.amplitude,
    )
    for a, b in zip(
        loop.inputs(x, s, "bptt"), loop.compensated(model, x, s, "bptt", 0), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1.0e-6)
    for a, b in zip(
        loop.compensated(model, x, s, "bptt", 4),
        loop.compensated(model, x, hidden, "bptt", 4),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, atol=1.0e-6)
