"""Check actor parity, causal action history, and the detached JEPA control arm."""

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gap import run
from zuanfeng import bundle, physics, policy
from zuanfeng.rollout import rollout


def test_recorder_and_history() -> None:
    """Compare original physics, prior commands and offline actor replay."""
    actor = jax.tree.map(jnp.asarray, bundle.extract(run.SOURCE, 3))
    scene = run.scene(jax.random.key(37), 4, True)
    tr, obs, action = run.record(actor, scene)
    reference = rollout(actor, scene, stable_grad=True)
    np.testing.assert_allclose(tr.ticks, reference.ticks, atol=1e-5, rtol=1e-4)
    np.testing.assert_array_equal(obs[0, :, 10:], 0)
    np.testing.assert_allclose(obs[1:, :, 10:], 3 * (action[:-1] - physics.NEUTRAL), atol=1e-6)
    h = run.encode(actor, obs)
    previous = jnp.concatenate([jnp.zeros_like(h[:1]), h[:-1]])
    replay, _ = policy._act(actor, obs, previous)
    np.testing.assert_allclose(action, replay, atol=1e-5, rtol=1e-4)


def test_aux_gradient() -> None:
    """Check encoder gradient scaling and the stop-gradient target."""
    h = jnp.arange(12, dtype=jnp.float32).reshape(3, 2, 2)
    action = jnp.zeros((3, 2, 4))
    head = (jnp.ones((6, 2)), jnp.zeros(2), jnp.eye(2), jnp.zeros(2))

    def loss(features: jax.Array, weight: float) -> jax.Array:
        return run.errors(head, features, action, weight)[0]

    np.testing.assert_array_equal(jax.grad(loss)(h, 0.0), 0)
    g = jax.grad(loss)(h, 1.0)
    assert np.any(g[:-1] != 0)
    np.testing.assert_array_equal(g[-1], 0)
    np.testing.assert_allclose(jax.grad(loss)(h, 10.0), 10 * g, atol=1e-5)


def test_dropout_preserves_first_frame_and_original_rollout() -> None:
    """Check phase, exact per-block rate, routing and the 25 Hz reference path."""
    from experiments.gap import dropout

    actor = policy.load_policy(run.SOURCE)
    scene = run.scene(jax.random.key(52), 4, False)
    missed = dropout.missing_frames(jax.random.key(17), 4)
    np.testing.assert_array_equal(missed[0], False)
    np.testing.assert_array_equal(missed[1:31].reshape(6, 5, 4).sum(1), 1)
    reference = rollout(actor, scene)
    ticks, route = dropout.fly(actor, scene, jnp.zeros_like(missed))
    np.testing.assert_allclose(ticks, reference.ticks, atol=1e-5, rtol=1e-4)
    held_ticks, held_route = dropout.fly(actor, scene, missed)
    np.testing.assert_array_equal(route, held_route)
    assert np.any(ticks != held_ticks)
