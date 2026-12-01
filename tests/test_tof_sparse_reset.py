"""Sparse sensor resets preserve terminal data and never write padded worlds."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.spatial.transform import Rotation

from crazyflow.tof.config import EnvConfig
from crazyflow.tof.env import ToFEnv
from crazyflow.tof.scene import raycast

OBSERVATION_FIELDS = (
    "actor_history",
    "critic_history",
    "obs",
    "critic_obs",
    "depth",
    "auxiliary_depth",
)


@pytest.fixture(scope="module")
def environment() -> ToFEnv:
    return ToFEnv(
        EnvConfig(
            num_maps=4,
            map_mode="fixed_pool",
            map_pool_distances=(1.5, 0.4),
            maps_per_level=2,
            map_size=4.0,
            hover_hold_seconds=2.0,
            enable_difficulty_curriculum=False,
            domain_randomization=False,
            observation_noise=False,
        ),
        70,
        "cpu",
    )


@pytest.mark.parametrize("count", [0, 1, 63, 64, 65, 70])
def test_sparse_reset_handles_empty_full_and_partial_blocks(environment: ToFEnv, count: int):
    env = environment
    fresh = env._reset(jax.random.PRNGKey(123), observe=False)
    expected = env._observe(fresh, invalid_rate=jnp.array(0.0))
    # Reversed/noncontiguous IDs catch assumptions about a reset prefix. The
    # final incomplete block pads with out-of-range IDs, which must be dropped.
    ids = (np.arange(70) * 13) % 70
    done = jnp.zeros(70, bool).at[ids[:count]].set(True)
    result = jax.jit(lambda state, mask: env._observe_resets(state, mask, jnp.array(0.0)))(
        fresh, done
    )
    for field in OBSERVATION_FIELDS:
        actual = np.asarray(getattr(result, field))
        np.testing.assert_allclose(
            actual[np.asarray(done)],
            np.asarray(getattr(expected, field))[np.asarray(done)],
            rtol=1e-6,
            atol=5e-5,
        )
        np.testing.assert_array_equal(
            actual[~np.asarray(done)], np.asarray(getattr(fresh, field))[~np.asarray(done)]
        )
    np.testing.assert_array_equal(result.sim.states.pos, fresh.sim.states.pos)
    np.testing.assert_array_equal(result.map_id, fresh.map_id)
    np.testing.assert_array_equal(result.key, fresh.key)


def test_sparse_step_matches_full_reset_and_keeps_pre_reset_terminal_depth(environment: ToFEnv):
    env = environment
    initial = env.reset(jax.random.PRNGKey(125))
    initial = initial.replace(
        steps=jnp.where(jnp.arange(70) < 65, env.cfg.max_episode_steps - 1, 0).astype(jnp.int32)
    )
    action = jnp.zeros((70, 4))
    original = env._observe_resets
    try:
        # Reference uses the original full-batch reset sensor pass. Freeze it
        # into its own executable before restoring the sparse implementation.
        env._observe_resets = lambda fresh, done, p: env._observe(fresh, invalid_rate=p)
        full_step = jax.jit(lambda state, raw: env._step(state, raw))
        expected, expected_terminal = full_step(initial, action)
        expected.obs.block_until_ready()
    finally:
        env._observe_resets = original
    sparse_step = jax.jit(lambda state, raw: env._step(state, raw))
    actual, terminal = sparse_step(initial, action)
    for left, right in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(left, right, atol=1e-5)
    for left, right in zip(
        jax.tree.leaves(expected_terminal), jax.tree.leaves(terminal), strict=True
    ):
        np.testing.assert_array_equal(left, right)
    done = np.asarray(terminal.done)
    assert np.sum(done) >= 65
    np.testing.assert_array_equal(actual.recent_outcomes, initial.recent_outcomes)
    np.testing.assert_array_equal(actual.outcome_cursor, initial.outcome_cursor)
    np.testing.assert_array_equal(actual.map_reset_batches, initial.map_reset_batches)
    assert int(actual.episode_count) == int(initial.episode_count) + int(np.sum(done))
    np.testing.assert_array_equal(actual.steps[done], 0)
    np.testing.assert_array_equal(actual.actor_history[done, :-1], 0)
    np.testing.assert_array_equal(actual.critic_history[done, :-1], 0)
    np.testing.assert_array_equal(actual.obs[~done], terminal.terminal_obs[~done])
    rotation = Rotation.from_quat(terminal.terminal_quat).as_matrix()
    origins = terminal.terminal_pos[:, None] + jnp.einsum("nij,rj->nri", rotation, env._offsets)
    directions = jnp.einsum("nij,rj->nri", rotation, env._rays)
    depth = raycast(env.scene, origins, directions, initial.map_id, env.cfg.camera_max_distance)
    # Independently rendering the terminal pose changes XLA fusion, so compare
    # in metres at floating-point precision, rather than scaled observations.
    np.testing.assert_allclose(
        terminal.terminal_critic_obs[:, -64:] / 30, depth[:, :64], rtol=1e-5, atol=2e-5
    )
    assert not np.array_equal(actual.obs[done], terminal.terminal_obs[done])
