"""Regression checks for visual fine-tuning, camera gradients and actuator limits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import physics as ph
from zuanfeng import policy, task, vision
from zuanfeng.rgb_train import costs
from zuanfeng.rollout import rollout


def test_zero_extension_and_full_attitude_range() -> None:
    _, actor = policy.load_policy("assets/policies/rgb.npz")
    with pytest.raises(ValueError):
        policy.expand_rgb(actor, 4)
    extended = policy.expand_rgb(actor, 6)
    x = jax.random.normal(jax.random.key(5), (3, 14 * 6))
    old = policy.command(ph.NEUTRAL, policy.mlp(actor, x[:, :70]))
    new = policy.command(ph.NEUTRAL, policy.mlp(extended, x))
    np.testing.assert_allclose(old, new, atol=1e-6)
    raw = jnp.full((2, 8), 40.0).at[1].set(-40.0)
    u = policy.command(ph.NEUTRAL, raw)
    np.testing.assert_allclose(u[0, :2], np.pi / 6)
    np.testing.assert_allclose(u[1, :2], -np.pi / 6)
    np.testing.assert_allclose(u[:, 3], [1.0, ph.HOVER - 0.26 - 0.21], atol=1e-6)


def test_solid_frame_coverage_and_smooth_backward_pass() -> None:
    p = jnp.array([[-0.75, 0.02, 0.04], [0.1, 0.0, 0.0], [-0.8, 0.02, 0.05]])
    rot = jnp.broadcast_to(jnp.eye(3), (3, 3, 3))
    half = jnp.tile(jnp.array([0.2, 0.055]), (3, 1))

    def run(pos, solid):
        return vision.render(pos, rot, jnp.zeros(3), half, solid=solid)[..., 2]

    solid = run(p, 2)
    smooth = run(p, 0)
    # Four subpixel samples, constant background and clipping at one.
    assert set(np.round(np.asarray(solid[0]) * 1000).astype(int).ravel()) <= {
        12,
        262,
        512,
        762,
        1000,
    }
    assert solid[0].max() > 0.7
    np.testing.assert_array_equal(solid[1], smooth[1])
    np.testing.assert_array_equal(solid[2], smooth[2])
    grad = jax.grad(lambda pos: run(pos, 2).sum())(p)
    assert jnp.isfinite(grad).all() and jnp.linalg.norm(grad[0]) > 0


def test_stabilization_preserves_rollout_and_clearance_gradient() -> None:
    scene = task.sample(jax.random.key(13), 3)
    _, actor = policy.load_policy("assets/rgb2/controlled.npz")

    def forward(p, stable):
        path = rollout(p, scene, "rgb", stable_grad=stable, record=True)
        return path.action, path.rgb

    normal, stable = jax.jit(lambda p: (forward(p, False), forward(p, True)))(actor)
    for a, b in zip(normal, stable, strict=True):
        np.testing.assert_array_equal(a, b)

    def loss(p):
        tr = rollout(p, scene, "rgb", stable_grad=True, augment=True, solid=2)
        return sum(c.mean() for c in costs(tr, scene))

    value, grad = jax.jit(jax.value_and_grad(loss))(actor)
    assert jnp.isfinite(value)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(grad))
    assert jnp.linalg.norm(grad[-1][0][:, 4:]) > 0
