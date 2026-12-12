"""Regression tests for geometry, timing, observability and the learning paths."""

from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from zuanfeng import physics as ph
from zuanfeng import policy as net
from zuanfeng import task
from zuanfeng.ppo import advantages
from zuanfeng.rollout import rollout
from zuanfeng.world import model_step


def hover(n):
    x = jnp.zeros((n, 17)).at[:, 6].set(1.0)
    return x.at[:, 13:].set(ph.rpm(ph.MASS * 9.81 / 4))


def test_xml_matches_collision_and_swept_slab():
    model = mujoco.MjModel.from_xml_path("assets/drones/cf21B_500.xml")
    np.testing.assert_allclose(task.BOX, model.geom("col_box").size)
    s = task.sample(jax.random.key(2), 4, roll=0.0, height=0.11)
    # All four exit. One clips the lip after its centre crosses, one grazes
    # the bottom edge at entry, and the last goes around the opening.
    states = jnp.broadcast_to(hover(4), (192, 4, 17))
    states = states.at[:, :, 0].set(jnp.linspace(-1.0, 1.0, 192)[:, None])
    states = states.at[99, 1, 2].set(0.036).at[91, 2, 2].set(-0.036).at[:, 3, 1].set(0.25)
    result = task.assess(states.reshape(32, 6, 4, 17), s)
    np.testing.assert_array_equal(result["success"], [True, False, False, False])
    assert result["event_tick"][1] == 100
    assert result["margin"][0] == pytest.approx(0.035, abs=1.0e-6)


def test_native_hover_delay_gradients():
    x = hover(2)
    d = jnp.broadcast_to(jnp.array([1.0, 1.0, 0.0, 0.0, 0.0]), (6, 2, 5))
    u = jnp.broadcast_to(ph.NEUTRAL, (2, 4))

    @jax.jit
    def sim(a):
        return ph.step(x, u, a, d)

    rest, _ = sim(u)
    np.testing.assert_allclose(rest, x, atol=1.0e-5, rtol=1.0e-6)
    changed = u.at[1, 0].set(0.18)
    _, ticks = sim(changed)
    np.testing.assert_allclose(ticks[:4, 0], ticks[:4, 1], atol=1.0e-5)
    assert ticks[-1, 1, 10] > 0

    def roll(a):
        return sim(a)[0][1, 10]

    grad = jax.jit(jax.grad(roll))(changed)
    assert jnp.isfinite(grad).all()
    diff = (roll(changed.at[1, 0].add(0.001)) - roll(changed.at[1, 0].add(-0.001))) / 0.002
    assert float(grad[1, 0]) == pytest.approx(float(diff), rel=0.01)


def test_rgb_no_state_or_reference_bypass(tmp_path: Path):
    actor = net.init(jax.random.key(77), [net.RGB_DIM, 16, 16, 4])
    path = tmp_path / "rgb.npz"
    net.save(path, "rgb", actor)
    kind, p = net.load_policy(path)
    run = jax.jit(lambda s: rollout(p, s, kind).action)
    scene = task.sample(jax.random.key(0), 3)
    a = run(scene)
    b = run(scene._replace(ref=jnp.zeros_like(scene.ref), ff=jnp.full_like(scene.ff, 0.4)))
    np.testing.assert_array_equal(a, b)
    other_speed = scene.initial.at[:, 7:10].add(0.4)
    c = run(scene._replace(initial=other_speed))
    np.testing.assert_array_equal(a[0], c[0])
    assert not np.allclose(a[1:], c[1:])
    assert jnp.all(jnp.abs(a) <= net.LIMIT) and jnp.all(a[..., 3] >= 0)


@pytest.mark.parametrize("inc", [True, False])
def test_world_action_jacobian_and_unit_quaternion(inc):
    m = net.init(jax.random.key(8), [26, 32, 16 if inc else 10])
    d = jnp.array([1.0, 1.0, 0.0, 0.0, 0.0])

    def step(u):
        return model_step(m, hover(1)[0], ph.NEUTRAL, u, d, inc)

    np.testing.assert_allclose(jnp.linalg.norm(step(ph.NEUTRAL)[3:7]), 1.0, rtol=1.0e-6)
    g = jax.jacrev(step)(ph.NEUTRAL)
    assert jnp.isfinite(g).all() and jnp.linalg.norm(g) > 0


def test_advantages_stop_at_episode_boundary():
    r = jnp.ones((3, 2))
    v = jnp.full_like(r, 0.5)
    actual = advantages(r, v, gamma=1.0, lam=1.0)
    np.testing.assert_allclose(actual, [[2.5, 2.5], [1.5, 1.5], [0.5, 0.5]])
