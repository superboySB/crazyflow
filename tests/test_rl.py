"""Regression checks for privileged PPO, asymmetric PPO and online DAgger."""

from argparse import Namespace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from zuanfeng import physics as ph
from zuanfeng import policy, rl, task


def test_advantages_stop_at_terminal_decision() -> None:
    rewards = jnp.array([[1.0, 1.0], [2.0, 0.5]])
    values = jnp.array([[0.2, 0.7], [0.5, -0.1]])
    last = rewards[1] - values[1]
    first = rewards[0] + 0.99 * values[1] - values[0] + 0.99 * 0.95 * last
    np.testing.assert_allclose(rl._gae(rewards, values), jnp.stack((first, last)), atol=1e-6)


def test_gru_replay_excludes_privileged_reference() -> None:
    keys = jax.random.split(jax.random.key(20), 3)
    p = policy.init_rate(keys[0])
    scene = task.sample(keys[1], 3, max_roll=40.0)
    noise = jax.random.normal(keys[2], (task.N, 3, 4))
    sigma = jnp.array([0.1, 0.1, 0.025, 0.07])

    @jax.jit
    def collect(s: task.Scene) -> rl.Batch:
        return rl._collect(p, None, s, noise, sigma, jnp.zeros((task.N, 3, 1), bool), False)

    path = collect(scene)
    changed = collect(scene._replace(ref=scene.ref + 0.1))
    np.testing.assert_array_equal(path.obs, changed.obs)
    np.testing.assert_array_equal(path.draw, changed.draw)
    assert not np.allclose(path.privileged, changed.privileged)
    assert not np.allclose(path.reward, changed.reward)
    # The GRU sees the same executed previous actions on all PPO epochs.
    np.testing.assert_allclose(rl._replay(p, path.obs) + sigma * noise, path.draw, atol=1e-6)
    controls = rl._command(path.draw)
    assert jnp.all(jnp.abs(controls - policy.OFFSET) <= policy.RATE_SCALE)


@pytest.mark.parametrize("method", ["teacher", "ppo", "dagger"])
def test_update_and_actor_export(method: str, tmp_path: Path) -> None:
    """All routes update the actor, with a critic only for the two PPO routes."""
    keys = jax.random.split(jax.random.key(15), 4)
    scene = task.sample(keys[0], 4, max_roll=40.0)
    previous = jnp.broadcast_to(ph.NEUTRAL, (4, 4))
    width = rl._state(scene.initial, previous, scene, jnp.array(0)).shape[-1]
    expert = rl._mlp_init(keys[1], width, 4)
    actor = expert if method == "teacher" else policy.init_rate(keys[2])
    critic = rl._mlp_init(keys[3], width, 1)
    args = Namespace(
        method=method,
        seed=31,
        lr=0.0002,
        batch=4,
        steps=2,
        epochs=2,
        minibatches=2,
        noise=0.05,
        height_min=0.05,
        height=0.066,
        domain_min=0.85,
        domain=1.24,
        max_roll=40.0,
    )
    start, chunk = rl._make(args, actor, expert if method == "dagger" else None, critic)
    trained, metrics = chunk(start, jnp.array([1, 2]))
    assert np.isfinite(metrics).all()
    assert any(not np.array_equal(actor[k], trained[0][k]) for k in actor)
    changed = any(not np.array_equal(critic[k], trained[2][k]) for k in critic)
    assert changed == (method != "dagger")
    if method == "teacher":
        ticks = rl.teacher_rollout(trained[0], scene)
        assert ticks.shape == (task.N, ph.TICKS, args.batch, 17)
        assert jnp.isfinite(ticks).all()
    else:
        path = tmp_path / "actor.npz"
        policy.save(path, trained[0])
        restored = policy.load_policy(path)
        assert policy.is_rate(restored)
        assert restored.keys() == actor.keys()
        for k in restored:
            np.testing.assert_array_equal(restored[k], trained[0][k])
    if method == "dagger":
        assert metrics[0, -1] == 1 and metrics[1, -1] < 0.2
