"""Physical response of the RGB planner's reference tracker."""

import jax
import jax.numpy as jnp
import numpy as np

from crazyflow import physics as ph
from rgb_yopo import pilot


def test_hover_motor_delay_and_command_limits():
    pos = jnp.zeros((3, 3)).at[:, 2].set(1.0)
    yaw = jnp.array([0.0, 0.0, jnp.pi - 0.1])
    x = pilot.initialize(pos, yaw)
    ref = jnp.zeros((3, 3, 3)).at[:, 0].set(pos).at[1, 2, 2].set(2).at[2, 2, 2].set(100)
    new, ticks, u = pilot.step(x, ref, yaw.at[2].set(-jnp.pi + 0.1))
    assert ticks.shape == (3, 3, 17) and ph.DT == 1 / 50 and ph.H == 1 / 150
    np.testing.assert_allclose(new[0], x[0], atol=1e-5, rtol=1e-6)
    np.testing.assert_allclose(u[0], ph.HOVER, atol=1e-6)
    np.testing.assert_array_equal(new, ticks[-1])
    # A climb command accelerates the rotors before the vehicle can move.
    np.testing.assert_allclose(ticks[0, 1, :10], x[1, :10], atol=1e-6)
    assert jnp.all(ticks[0, 1, 13:] > x[1, 13:]) and ticks[1, 1, 9] > 0
    np.testing.assert_allclose(u[2], [ph.HIGH[0], 0, 0, 5.5 * 0.2], atol=2e-6)


def test_quintic_climb_and_translation_then_hold():
    # One vertical climb and two point-to-point paths, all starting at hover.
    duration = jnp.array([1.5, 3.0, 2.0])
    delta = jnp.array([[0.0, 0.0, 1.0], [6.0, 2.0, 0.5], [4.0, 1.2, 0.8]])
    angle = jnp.array([0.0, 1.0, -0.4])
    initial = jnp.zeros_like(delta).at[:, 2].set(0.2)
    x = pilot.initialize(initial, jnp.zeros_like(angle))

    def profile(t):
        s = jnp.clip(t / duration, 0, 1)
        pos = s**3 * (10 - 15 * s + 6 * s**2)
        vel = 30 * s**2 * (1 - s) ** 2 / duration
        acc = 60 * s * (1 - 3 * s + 2 * s**2) / duration**2
        ref = jnp.stack((pos, vel, acc), axis=-1)[..., None] * delta[:, None, :]
        return ref.at[:, 0].add(initial), pos * angle

    def advance(x, t):
        new, _, _ = pilot.step(x, *profile(t))
        return new, new

    times = jnp.arange(300) * ph.DT
    last, path = jax.lax.scan(advance, x, times)
    reference, _ = jax.vmap(profile)(times + ph.DT)
    error = jnp.linalg.norm(path[:, :, :3] - reference[:, :, 0], axis=-1)
    print("Position error [m], peak", error.max(axis=0), "RMS", jnp.sqrt((error**2).mean(0)))
    assert jnp.all(error.max(axis=0) < jnp.array([0.03, 0.04, 0.07]))
    np.testing.assert_allclose(last[:, :3], initial + delta, atol=5e-4)
    np.testing.assert_allclose(last[:, 7:10], 0, atol=1e-3)
    rot = ph.rotation(last)
    np.testing.assert_allclose(jnp.arctan2(rot[:, 1, 0], rot[:, 0, 0]), angle, atol=1e-3)


def test_reference_gradients_through_real_rotors():
    yaw = jnp.zeros(1)
    x = pilot.initialize(jnp.zeros((1, 3)), yaw)

    def final_pos(ref):
        return pilot.step(x, ref, yaw)[0][0, :3]

    jac = jax.jit(jax.jacrev(final_pos))(jnp.zeros((1, 3, 3)))
    assert jnp.isfinite(jac).all() and jac[2, 0, 2, 2] > 0
