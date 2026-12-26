"""Independent checks for dynamics, impulses, observations, scoring and gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow import Control, Drone, Dynamics, Sim
from juggle.evaluate import report
from juggle.objective import loss
from juggle.physics import (
    DIST,
    LIGHT,
    ORIGINAL,
    SUBSTEPS,
    advance,
    impact,
    initialize,
    model_params,
    setup,
)
from juggle.policy import init_policy, observe
from juggle.task import events, reset, rollout
from juggle.train import load, save


@pytest.fixture(scope="module")
def parameters():
    return setup(model_params())


def test_native_simulator_agrees(parameters):
    p, c = parameters
    sim = Sim(drone=Drone.cf21B_500, dynamics=Dynamics.first_principles, control=Control.body_rate)
    w = initialize(jnp.array([[0.0, 0.0, 1.0]]), jnp.array([[0.0, 0.0, 1.8]]), jnp.zeros((1, 3)), p)
    sim.data = sim.data.replace(
        states=sim.data.states.replace(pos=w.pos[:, None], rotor_vel=w.rpm[:, None])
    )
    simulate = jax.jit(lambda state, action: advance(state, action, p, c, jnp.zeros_like(w.pos)))
    for command in ((0.4, -0.2, 0.1, 0.47), (0.1, 0.1, 0.05, 0.41), (-0.8, 0.4, 0.0, 0.35)):
        cmd = jnp.array([command])
        w = simulate(w, cmd)
        sim.body_rate_control(cmd[:, None])
        sim.step(SUBSTEPS)
        for a, b in (
            (w.pos, sim.data.states.pos),
            (w.quat, sim.data.states.quat),
            (w.vel, sim.data.states.vel),
            (w.omega, sim.data.states.ang_vel),
            (w.rpm, sim.data.states.rotor_vel),
        ):
            np.testing.assert_allclose(a, b[:, 0], rtol=2e-5, atol=2e-5)


def test_reset_and_no_hidden_ball_information(parameters):
    p, _ = parameters
    w, plant, wind, e = reset(jax.random.key(4), 128, p, "nominal")
    assert observe(w).shape == (128, 24)
    assert (jnp.abs(w.pos[:, :2]) <= 0.07).all()
    assert (jnp.abs(w.ball[:, :2]) <= 0.07).all()
    assert (w.pos[:, 2] >= 0.9).all() and (w.pos[:, 2] <= 1.1).all()
    assert (w.ball[:, 2] >= 1.5).all() and (w.ball[:, 2] <= 2.0).all()
    assert not (wind.any() or w.speed.any() or w.omega.any() or w.vel.any())
    np.testing.assert_allclose(e, 0.8)
    assert plant is p
    np.testing.assert_allclose(observe(w)[:, 15:18], w.ball - w.pos)


@pytest.mark.parametrize("mass", [LIGHT, ORIGINAL])
def test_contact_conservation_and_separation(parameters, mass):
    p, _ = parameters
    pos = jnp.array([[0.0, 0.0, 1.0]])
    ball = pos + jnp.array([[0.014, 0.0, DIST - 0.001]])
    w = initialize(pos, ball, jnp.array([[0.1, 0.0, -3.5]]), p)
    after, hit = impact(w, p, mass, 0.8, DIST + 0.001)
    assert bool(hit[0])

    def momentum(state):
        return state.vel * p["mass"] + mass * state.speed

    np.testing.assert_allclose(momentum(w), momentum(after), atol=2e-7)
    np.testing.assert_allclose(
        after.speed[0, 2] - after.vel[0, 2] + 0.014 * after.omega[0, 1], 0.8 * 3.5, atol=2e-6
    )
    np.testing.assert_allclose(
        after.omega[0, 1] * p["J"][1, 1], 0.014 * mass * (after.speed[0, 2] + 3.5), atol=1e-7
    )
    np.testing.assert_allclose(after.ball[0, 2] - after.pos[0, 2], DIST, atol=1e-6)
    assert not impact(w._replace(speed=-w.speed), p, mass, 0.8, DIST + 0.001)[1].any()
    assert not impact(w._replace(ball=ball.at[0, 0].set(0.051)), p, mass, 0.8, DIST + 0.001)[
        1
    ].any()


def test_strict_boundaries(parameters):
    p, _ = parameters
    pos = jnp.array([[0.0, 0.0, 1.0]])
    before = initialize(pos, pos + jnp.array([[0.0, 0.0, DIST]]), jnp.array([[0.0, 0.0, -3.5]]), p)
    after = before._replace(speed=-before.speed)
    hit, true, _, wrong, _, done = events(
        before, after, 100, 100 - jnp.array([3, 4, 15, 16, 35, 36]), 35
    )
    np.testing.assert_array_equal(hit, [0, 1, 1, 1, 1, 1])
    np.testing.assert_array_equal(true, [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(wrong, [0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(done, wrong)


def test_gradients_and_checkpoint(parameters, tmp_path):
    p, c = parameters
    net = init_policy(jax.random.key(2))
    gradient = jax.jit(jax.grad(lambda x: loss(x, jax.random.key(1), 8, p, c)[0]))(net)
    assert all(np.isfinite(x).all() and np.linalg.norm(x) > 0 for x in jax.tree.leaves(gradient))
    path = tmp_path / "pilot.npz"
    save(path, net, model_params(), 5)
    restored, model, step = load(path)
    assert step == 5 and model == model_params()
    for a, b in zip(jax.tree.leaves(net), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(a, b)


def test_closed_loop_no_hidden_restart():
    net, model, _ = load("release/tune/best.npz")
    p, c = setup(model)
    for suite in ("nominal", "original"):
        r = jax.device_get(jax.jit(lambda: rollout(net, jax.random.key(531), 32, p, c, suite))())
        scores = report(r)
        assert scores["true_hits_without_impulse"] == 0
        assert (r.terminated.sum(axis=0) <= 1).all()
        assert (r.alive[1:] == (r.alive[:-1] & ~r.terminated[:-1])).all()
        if suite == "nominal":
            assert scores["success"] >= 24
        else:
            assert scores["full_10s"] == 0
