"""Check the training-only three-action forecaster and the target stop-gradient."""

import jax
import jax.numpy as jnp
import numpy as np

from gap_jepa import clearance


def test_transition_conditions_on_actions_but_detaches_labels() -> None:
    v = jnp.tile(
        jnp.asarray([[-0.16, -0.08], [0.16, -0.08], [0.16, 0.08], [-0.16, 0.08]]), (3, 1, 1)
    )
    n = jnp.ones((3, 4), bool)
    p = {"center": jnp.zeros(4), "scale": jnp.ones(4)}
    clearance.initialize(p, jax.random.key(7))
    z = jax.random.normal(jax.random.key(8), (12, 3, 64))
    u = jax.random.normal(jax.random.key(9), (12, 3, 4))
    x = jnp.zeros((12, 3, 17)).at[..., 6].set(1).at[..., 0].set(-0.6).at[..., 2].set(0.03)
    margin = jnp.linspace(-0.02, 0.03, 12)[:, None] * jnp.ones((1, 3))
    g = clearance.geometry(x, margin, v, n)
    np.testing.assert_allclose(g[..., 6], 18 * margin, atol=1.0e-6)
    np.testing.assert_allclose(g[..., 1], 0.39, atol=1.0e-6)
    np.testing.assert_allclose(g[..., 5], 1.0)

    def objective(p: dict, z: jax.Array, u: jax.Array, x: jax.Array, m: jax.Array) -> jax.Array:
        return clearance.loss(p, z, u, x, m, v, n)[0]

    before, grads = jax.value_and_grad(objective, argnums=(0, 1, 2, 3, 4))(p, z, u, x, margin)
    assert jnp.isfinite(before)
    assert before != objective(p, z, u.at[-2].add(3.0), x, margin)
    # The last command would lead to a sample beyond this sequence.
    assert before == objective(p, z, u.at[-1].add(3.0), x, margin)
    for key in ("forward.frame", "forward.frame_in", "forward.frame_out"):
        assert jnp.linalg.norm(grads[0][key]) > 0
    assert jnp.linalg.norm(grads[1]) > 0
    np.testing.assert_array_equal(grads[1][-clearance.K :], 0.0)
    for grad in grads[2:]:
        np.testing.assert_array_equal(grad, 0.0)
