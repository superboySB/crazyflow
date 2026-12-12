"""Trajectory constraints, nominal inverse dynamics and real-plant controls."""

import jax
import jax.numpy as jnp
import numpy as np

from zuanfeng import physics as ph
from zuanfeng import reference, task


def test_gate_constraints() -> None:
    p = jnp.array([[-1.65, 0.18, -0.13], [-1.5, 0, 0], [-1.35, -0.18, 0.13]])
    v = jnp.array([[1.8, -0.15, 0.15], [2.0, 0, 0], [2.2, 0.15, -0.15]])
    roll = jnp.deg2rad(jnp.array([-30.0, 0, 30.0]))
    path = jax.jit(reference.plan)(p, v, roll)
    assert path.shape == (33, 3, 10)
    np.testing.assert_allclose(path[0, :, :6], jnp.concatenate([p, v], -1), atol=1e-6)
    np.testing.assert_allclose(path[20, :, :3], 0, atol=1e-6)
    assert (jnp.diff(path[..., 0], axis=0) > 0).all()
    assert (path[-1, :, 0] > 0.25).all()
    local_v = (task.frame(roll) @ path[20, :, 3:6, None])[..., 0]
    np.testing.assert_allclose(local_v[:, 2], 0, atol=1e-6)
    np.testing.assert_allclose(path[19:22, :, 6], jnp.tile(roll, (3, 1)), atol=1e-6)
    np.testing.assert_allclose(path[19:22, :, 7:9], 0, atol=1e-6)

    def objective(x: jax.Array) -> jax.Array:
        return jnp.sum(reference.plan(x, v, roll)[..., 6:] ** 2)

    assert jnp.isfinite(jax.jit(jax.grad(objective))(p)).all()


def test_flatness_inverse() -> None:
    path = np.asarray(task.sample(jax.random.key(2), 256).ref)
    p, v = path[..., :3], path[..., 3:6]
    roll, pitch = path[..., 6], path[..., 7]
    axis = np.stack([np.sin(pitch) * np.cos(roll), -np.sin(roll), np.cos(pitch) * np.cos(roll)], -1)
    lift = path[..., 9:10] * reference.MAX_THRUST / reference.MASS
    lift -= (reference.DRAG_Z - reference.DRAG) * np.sum(v * axis, axis=-1, keepdims=True)
    u = lift * axis - np.array([0, 0, reference.G])
    # Integral of dv/dt + beta*dp/dt = u is exact for piecewise-linear u.
    actual = np.diff(v, axis=0) + reference.DRAG * np.diff(p, axis=0)
    np.testing.assert_allclose(actual, (u[1:] + u[:-1]) * ph.DT / 2, atol=1e-6)
