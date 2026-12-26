"""Checks on the geometry and information limits of the S10 decoder."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from cinema import amp, paper_scenes, paper_task
from cinema.sector_decode import ranges


def test_contract_and_gradient_boundary():
    for shape in ((30,), (1, 29), (1, 31), (2, 1, 30)):
        with pytest.raises(ValueError, match=r"\[B,30\]"):
            ranges(jnp.zeros(shape))
    g = jnp.array([[-1.0] * 30, [0.0] * 30, [3.0] * 30])
    pred, tangent = jax.jvp(ranges, (g,), (jnp.ones_like(g),))
    assert pred.shape == g.shape and pred.dtype == jnp.float32
    assert jnp.all((0 <= pred) & (pred <= 30))
    np.testing.assert_array_equal(tangent, np.zeros_like(g))


def test_unit_pillars_half_step_and_seam():
    # First two cases put a pillar on opposite sides of the 354°/6° seam.
    centers = jnp.array([[1.9, 0.45], [2.0, -0.15], [-1.6, 0.0], [0.0, 2.15]])
    obs = jnp.pad(centers[:, None, :], ((0, 0), (0, 0), (0, 1)), constant_values=1.0)
    origin = jnp.zeros_like(centers)
    g = paper_task.sectors(origin, obs)
    pred = jax.jit(ranges)(g)
    truth = amp.distances(origin, obs)
    hit = truth < 3.0
    np.testing.assert_array_equal(pred < 3.0, hit)
    np.testing.assert_allclose(pred[hit], truth[hit], atol=2e-5)
    np.testing.assert_allclose(pred[0, 0], 1.9 - np.sqrt(1 - 0.45**2), atol=2e-5)
    np.testing.assert_allclose(pred[2, 15], 0.6, atol=2e-5)


def test_supported_walls_and_batch_independence():
    p = jnp.array([[0.0, 0.0], [5.4, -6.9], [-8.3, 4.2], [9.9, 0.1]])
    obs = jnp.zeros((len(p), 0, 3))
    g = paper_task.sectors(p, obs)
    pred = jax.jit(ranges)(g)
    truth = amp.distances(p, obs)
    near = truth < 4.0
    np.testing.assert_allclose(pred[near], truth[near], atol=2e-5)
    np.testing.assert_array_equal(jax.jit(ranges)(g[::-1]), pred[::-1])


def test_identical_gaps_can_hide_a_different_hit():
    # The 0° ray goes through a narrow gap. Neither 354° nor 6° reveals the
    # third centre, although it changes the true horizontal range by 4.1 m.
    p = jnp.zeros((1, 2))
    obs = jnp.array([[[4.55, 1.1, 1.0], [4.55, -1.1, 1.0], [6.9, 0.0, 1.0]]])
    g1 = paper_task.sectors(p, obs[:, :2])
    g2 = paper_task.sectors(p, obs)
    np.testing.assert_array_equal(g1, g2)
    np.testing.assert_allclose(amp.distances(p, obs[:, :2])[0, 0], 10.0)
    np.testing.assert_allclose(amp.distances(p, obs)[0, 0], 5.9)
    np.testing.assert_array_equal(ranges(g1), ranges(g2))


def test_random_near_hit_precision_and_recall():
    world = paper_scenes.batch(230913, 256, 4.0, count=20)
    g = paper_task.sectors(world.initial, world.obstacles)
    truth = amp.distances(world.initial, world.obstacles)
    pred = jax.jit(ranges)(g)
    near = truth < 2.0
    tp = np.count_nonzero((pred < 2.0) & near)
    assert tp / np.count_nonzero(pred < 2.0) > 0.97
    assert tp / np.count_nonzero(near) > 0.87
    assert np.mean(np.abs(pred - truth)[near] < 0.01) > 0.87


def test_direct_decode_receives_signed_observations_only(monkeypatch):
    from cinema import direct

    def forbid_extra_measurement(*args):
        raise AssertionError("decode requested first-hit measurements")

    monkeypatch.setattr(amp, "distances", forbid_extra_measurement)
    world = paper_scenes.batch(24102, 4, 1.0, count=10)
    x, prev, history = direct.initialize(world.initial, world.target[0])
    raw = paper_task.observation(x, prev, history, world.obstacles)
    z = direct.observe(x, prev, history, world.obstacles, "decode")
    np.testing.assert_array_equal(z, raw)
    substituted = raw.at[:, 28:].set(ranges(raw[:, 28:]))
    np.testing.assert_allclose(direct.encode(z, "decode"), direct.encode(substituted, "range"))
