import jax
import jax.numpy as j
import numpy as np
import pytest

from crazyflow.control import Control
from crazyflow.sim import Dynamics, Sim
from raptor import official, plant
from raptor.cases import Case
from raptor.evaluate import fly, inputs
from raptor.reference import eight
from raptor.train import rollout, sample, start


@pytest.mark.parametrize("hz", [500, 2000])
def test_native_rotor_control(hz):
    p, _ = plant.load()
    zero = j.zeros((1, 3))
    x, _ = plant.initial(p, zero, zero)
    args = plant.physical(p, j.ones((1, 4)))
    sim = Sim(freq=hz, dynamics=Dynamics.first_principles, control=Control.rotor_vel)
    fields = ("pos", "quat", "vel", "ang_vel", "rotor_vel")
    states = sim.data.states.replace(**dict(zip(fields, (v[:, None] for v in x), strict=True)))
    sim.data = sim.data.replace(states=states)
    for i in range(4):
        cmd = x.rpm.at[0, i].add(1000.0)
        sim.rotor_vel_control(cmd[:, None])
        sim.step(hz // 100)
        x = plant.advance(args, x, cmd, zero, hz // 100, hz)
        for key, y in zip(fields, x, strict=True):
            np.testing.assert_allclose(y, getattr(sim.data.states, key)[:, 0], rtol=2e-5, atol=4e-6)
        assert float(x.omega[0, 0]) != 0


def test_reference_is_differentiable():
    for t in [0.0, 3.0, 4.3, 6.0, 10.0]:
        r = eight(t)
        np.testing.assert_allclose(jax.jacfwd(eight)(j.array(t))[:3], r[3:], atol=5e-7)


def test_motor_gradients():
    p, _ = plant.load()
    zero = j.zeros((1, 3))
    x, _ = plant.initial(p, zero, zero)
    args = plant.physical(p, j.ones((1, 4)))

    def response(cmd):
        y = plant.advance(args, x, cmd, zero)
        return j.concatenate((y.omega[0], y.vel[0, 2:]))

    grad = jax.jacrev(response)(x.rpm)[:, 0]
    np.testing.assert_array_equal(j.sign(grad[:3]), j.sign(p["mixing_matrix"]))
    assert j.all(grad[-1] > 0)
    assert j.all(j.isfinite(grad))


def test_delays_and_clock():
    p, c = plant.load()
    w = official.load_weights()
    s = inputs([Case(), Case(send=10), Case(send=20), Case(obs=10)])
    run = fly(p, c, s, w, frames=8)
    assert run["valid"].all()
    np.testing.assert_allclose(run["rpm"][0], run["rpm"][0, 0][None].repeat(4, 0))
    assert j.all(run["rpm"][1, 1:3] == run["rpm"][0, 1:3])
    np.testing.assert_allclose(run["rpm"][2, 1], run["rpm"][1, 0], atol=0.02)
    assert j.any(run["rpm"][1, 0] != run["rpm"][0, 0])
    assert j.any(run["cmd_rpm"][1, 3] != run["cmd_rpm"][1, 0])
    with pytest.raises(ValueError):
        inputs([Case(obs=45)])


def test_bptt_has_physics_gradient():
    p, _ = plant.load()
    w = official.load_weights()
    s = sample(jax.random.key(256), 4, 1.0)
    x = start(p, w, s)

    def error(weights):
        return rollout(p, s, weights, x, x, 12, 0.6, False, w, 500)[0]

    grad = jax.jit(jax.grad(error))(w)
    for k in ("gru_weight_hh", "output_weight", "input_weight"):
        assert j.isfinite(grad[k]).all() and j.linalg.norm(grad[k]) > 1.0e-8


def test_scratch_does_not_depend_on_published_values():
    from raptor.official.weights import LAYERS
    from raptor.train import random_init

    w = official.load_weights()
    blank = {name: j.zeros(shape, j.float32) for name, (_, shape) in LAYERS.items()}
    a, b = (random_init(jax.random.key(17), v) for v in (blank, w))
    for key, value in a.items():
        np.testing.assert_array_equal(value, b[key])


def test_late_curriculum_gradient_and_bounds():
    from raptor.train import late_sample

    s = late_sample(jax.random.key(123), 256, 1.0)
    assert set(map(int, s.send)) == {0, 1, 2} and set(map(int, s.velocity)) == {0, 1, 2, 3, 4}
    assert set(map(int, s.latency)) == {0, 1, 2}
    p, _ = plant.load()
    w = official.load_weights()
    x = start(p, w, s, True)

    def loss(v):
        return rollout(p, s, v, x, x, 8, 0.6, False, w, 500)[0]

    assert j.all(j.isfinite(jax.jit(jax.grad(loss))(w)["output_weight"]))
