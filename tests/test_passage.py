"""Test the geometry and timing derivatives used only during passage training."""

import argparse
import tomllib

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow.paths import resource_path
from zuanfeng import passage, task
from zuanfeng import physics as ph
from zuanfeng.rollout import Trace


def test_sections_follow_projected_body_and_one_based_tick_time() -> None:
    # Yawing a square footprint by 45 degrees makes its forward extent longer.
    yaw = jnp.array([0.0, jnp.pi / 4])
    x = jnp.zeros((24, 2, 17))
    x = x.at[..., 5].set(jnp.sin(yaw / 2)).at[..., 6].set(jnp.cos(yaw / 2))
    x = x.at[..., 0].set(0.02 * (jnp.arange(len(x))[:, None] - 11.25))
    fractions = jnp.array([-1.0, 0.0, 1.0])
    states, t, valid = passage.at_gate(x, fractions)
    expected = fractions[:, None] * (task.WALL_HALF + task.BOX[0] * jnp.array([1.0, jnp.sqrt(2)]))
    assert valid.all()
    np.testing.assert_allclose(states[..., 0], expected, atol=1e-7)
    np.testing.assert_allclose(t, 12.25 + expected / 0.02, atol=2e-6)
    np.testing.assert_allclose(passage.at_time(x, t), states, atol=1e-7)
    clamped = passage.at_time(x, jnp.array([-1, 25]))
    np.testing.assert_array_equal(clamped, jnp.stack((x[0, 0], x[-1, 1])))


def test_first_forward_crossing_and_scaled_time_gradient() -> None:
    x = jnp.zeros((5, 1, 17)).at[..., 6].set(1)
    x = x.at[:, 0, 0].set(jnp.array([-0.03, -0.01, 0.03, -0.02, 0.02]))

    def crossing_time(shift: float, scale: float) -> jax.Array:
        _, t, _ = passage.at_gate(x.at[..., 0].add(shift), jnp.zeros(1), scale)
        return t[0, 0]

    # A constant forward shift moves the first event earlier by shift / 0.04 ticks.
    for scale in (0.0, 0.6, 1.0):
        t, dt = jax.value_and_grad(crossing_time)(0.0, scale)
        np.testing.assert_allclose(t, 2.25)
        np.testing.assert_allclose(dt, -scale / 0.04, atol=1e-6)


def test_steep_alignment_clearance_and_missed_pass_recovery() -> None:
    with resource_path("config/training.toml").open("rb") as f:
        a = argparse.Namespace(**tomllib.load(f)["speed5"])
    roll = jnp.deg2rad(jnp.array([65.0, -65.0]))
    scene = task.sample(jax.random.key(17), 2)._replace(roll=roll)
    x = jnp.zeros((11 * ph.TICKS, 2, 17))
    x = x.at[..., 0].set(a.vx * ph.H * (jnp.arange(len(x))[:, None] - 39.5))
    x = x.at[..., 3].set(jnp.sin(roll / 2)).at[..., 6].set(jnp.cos(roll / 2))
    x = x.at[..., 7].set(a.vx)

    def objective(states: jax.Array) -> tuple[jax.Array, tuple[jax.Array, ...]]:
        ticks = states.reshape(-1, ph.TICKS, 2, 17)
        return passage.event_loss(Trace(jnp.zeros((len(ticks), 2)), ticks), scene, a)

    evaluate = jax.jit(jax.value_and_grad(objective, has_aux=True))
    (aligned, (_, alignment, clearance, vx)), _ = evaluate(x)
    np.testing.assert_allclose(vx, a.vx)
    np.testing.assert_allclose(alignment, 0, atol=1e-10)

    # Delayed roll can leave the overlap itself perfectly aligned.
    late = x.at[:30, :, 3].set(0).at[:30, :, 6].set(1)
    (delayed, (_, lag, impact, _)), _ = evaluate(late)
    assert delayed > aligned and lag > alignment
    np.testing.assert_allclose(impact, clearance)

    # Move beyond the 7.5 mm margin along the short axis for both signs of roll.
    short = task.frame(roll)[:, 2]
    shifted = x.at[..., :3].add(0.009 * short)
    (offset, (_, _, impact, _)), grad = evaluate(shifted)
    assert offset > aligned and impact > clearance
    assert jnp.isfinite(grad).all()
    assert ((grad[..., :3].sum(0) * short).sum(-1) > 0).all()

    (missed, _), grad = evaluate(x.at[..., 0].set(-0.5))
    assert jnp.isfinite(missed) and jnp.isfinite(grad).all()
    assert (grad[-1, :, 0] < 0).all()
