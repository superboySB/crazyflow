"""Replay staging preserves behavior distributions and independent trajectories."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crazyflow.tof.appo import APPOBatch, make_learner, vtrace_targets
from crazyflow.tof.policy import Moments, gaussian_logprob
from crazyflow.tof.staging import APPOStagingPool
from crazyflow.tof.train import Transition, make_agent


def _batch(version: int, offset: float, std: float = 1.0, *, packed: bool = True) -> APPOBatch:
    horizon, worlds = 3, 2
    obs = jnp.arange(horizon * worlds * 2, dtype=jnp.float32).reshape(horizon, worlds, 2)
    obs = obs / 10 + offset
    critic_obs = jnp.arange(horizon * worlds * 3, dtype=jnp.float32).reshape(horizon, worlds, 3)
    critic_obs = critic_obs / 10 + offset
    next_critic_obs = jnp.concatenate((critic_obs[1:], critic_obs[-1:] + 0.25), axis=0)
    means = jnp.ones((horizon, worlds, 4)) * offset / 100
    actions = means + jnp.arange(4, dtype=jnp.float32) * std / 10
    logstd = jnp.full(4, jnp.log(std))
    done = jnp.array([[False, True], [True, False], [False, True]])
    transitions = Transition(
        obs,
        critic_obs,
        actions,
        gaussian_logprob(means, logstd, actions),
        jnp.zeros((horizon, worlds)),
        jnp.full((horizon, worlds), offset),
        done,
        None,
        means,
        next_critic_obs[-1:] if packed else next_critic_obs,
        done & jnp.array([[False, True], [False, False], [False, True]]),
    )
    initial_count = version * horizon * worlds
    final_count = (version + 1) * horizon * worlds

    def moments(dim: int, count: int) -> Moments:
        return Moments.create(dim).replace(
            mean=jnp.full(dim, offset, jnp.float32), count=jnp.asarray(count, jnp.float32)
        )

    return APPOBatch(
        transitions,
        logstd,
        jnp.asarray(version, jnp.int32),
        moments(2, initial_count),
        moments(3, initial_count),
        moments(2, final_count),
        moments(3, final_count),
    )


def _assert_equal(actual: Any, expected: Any) -> None:
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(a, b)


def test_capacity_one_preserves_original_scalar_metadata_and_array_identity() -> None:
    pool = APPOStagingPool(capacity=1)
    first = _batch(0, 1.0)
    assert pool.stage(first, 0) is first
    second = _batch(1, 2.0)
    assert pool.stage(second, 1) is second
    assert second.behavior_version.shape == ()
    assert second.behavior_logstd.shape == (4,)
    assert pool.source_versions == (1,)
    assert pool.active_count == 1
    assert pool.evicted_capacity == 1
    assert pool.merged_batch_size == 6


def test_two_segments_keep_true_behavior_std_versions_and_only_newest_normalizers() -> None:
    old, new = _batch(0, 1.0, std=0.5), _batch(1, 2.0, std=0.8)
    before = [jax.tree.map(np.array, batch) for batch in (old, new)]
    pool = APPOStagingPool(capacity=2)
    pool.stage(old, 0)
    merged = pool.stage(new, 1)
    assert merged is not None
    assert merged.transitions.obs.shape == (3, 4, 2)
    assert merged.transitions.next_critic_obs.shape == (1, 4, 3)
    np.testing.assert_array_equal(merged.transitions.obs[:, :2], old.transitions.obs)
    np.testing.assert_array_equal(merged.transitions.obs[:, 2:], new.transitions.obs)
    np.testing.assert_array_equal(merged.behavior_version, [0, 0, 1, 1])
    np.testing.assert_array_equal(
        merged.behavior_logstd,
        jnp.concatenate(
            (
                jnp.broadcast_to(old.behavior_logstd, (2, 4)),
                jnp.broadcast_to(new.behavior_logstd, (2, 4)),
            )
        ),
    )
    for name in ("actor_norm", "critic_norm", "next_actor_norm", "next_critic_norm"):
        assert getattr(merged, name) is getattr(new, name)
    assert float(merged.next_actor_norm.count) == 12
    assert pool.source_versions == (0, 1)
    assert pool.source_version_ranges == ((0, 0), (1, 1))
    assert pool.merged_batch_size == 12
    for actual, expected in zip((old, new), before, strict=True):
        _assert_equal(actual, expected)
    recomputed = gaussian_logprob(
        merged.transitions.means, merged.behavior_logstd, merged.transitions.actions
    )
    np.testing.assert_allclose(recomputed, merged.transitions.logprob, atol=1e-6)


def test_stale_and_future_segments_are_pruned_before_merging() -> None:
    pool = APPOStagingPool(capacity=2, max_policy_lag=2)
    pool.stage(_batch(0, 1), 0)
    pool.stage(_batch(1, 2), 1)
    merged = pool.stage(_batch(3, 3), 3)
    assert merged is not None
    np.testing.assert_array_equal(merged.behavior_version, [1, 1, 3, 3])
    assert pool.dropped_stale == 1
    assert pool.prune(4) == 1
    assert pool.source_versions == (3,)
    assert pool.prune(6) == 1
    assert pool.active_count == 0
    assert pool.stage(_batch(10, 4), 6) is None
    assert pool.dropped_future == 1
    assert pool.stage(_batch(0, 5), 6) is None
    assert pool.dropped_stale == 4


def test_mixed_full_and_packed_bootstraps_expand_within_each_source_segment() -> None:
    full, packed = _batch(0, 1, packed=False), _batch(1, 10, packed=True)
    pool = APPOStagingPool(capacity=2)
    pool.stage(full, 0)
    merged = pool.stage(packed, 1)
    assert merged is not None
    assert merged.transitions.next_critic_obs.shape == (3, 4, 3)
    np.testing.assert_array_equal(
        merged.transitions.next_critic_obs[:, :2], full.transitions.next_critic_obs
    )
    expected = jnp.concatenate(
        (packed.transitions.critic_obs[1:], packed.transitions.next_critic_obs), axis=0
    )
    np.testing.assert_array_equal(merged.transitions.next_critic_obs[:, 2:], expected)
    # The final bootstrap for the old trajectory is its own endpoint, rather
    # than the newly staged segment's first observation.
    assert not np.allclose(
        merged.transitions.next_critic_obs[-1, :2], packed.transitions.critic_obs[0]
    )


def test_vtrace_masks_and_returns_equal_independent_source_trajectories() -> None:
    old, new = _batch(0, 1, std=0.5), _batch(1, 7, std=0.8)
    pool = APPOStagingPool(capacity=2)
    pool.stage(old, 0)
    merged = pool.stage(new, 1)
    assert merged is not None

    def targets(batch: APPOBatch) -> Any:
        t = batch.transitions
        values = t.critic_obs[..., 0] / 10
        next_obs = t.next_critic_obs
        if next_obs.shape[0] == 1:
            next_obs = jnp.concatenate((t.critic_obs[1:], next_obs), axis=0)
        return vtrace_targets(
            t.rewards, values, next_obs[..., 0] / 10, t.done, t.logprob - 0.2, t.logprob, gamma=0.9
        )

    actual = targets(merged)
    independent = [targets(batch) for batch in (old, new)]
    for index, value in enumerate(actual):
        np.testing.assert_allclose(
            value, jnp.concatenate([result[index] for result in independent], axis=1), rtol=2e-6
        )


def test_vector_versions_std_run_compiled_learner_with_scalar_lag_diagnostics() -> None:
    cfg = {
        "hidden_dims": [4],
        "ppo_variant": "rsl_reference",
        "normalization_timing": "online",
        "num_minibatches": 2,
        "update_epochs": 1,
        "gamma": 0.9,
        "desired_kl": 0.0,
        "appo_max_policy_lag": 2,
    }
    agent, actor, critic = make_agent(13, 2, 3, cfg)
    # The old/new behavior distributions can differ genuinely; their exact
    # means/std/actions/logprobs remain associated with their own environments.
    old, new = _batch(0, 0.1, std=0.9), _batch(1, 0.2, std=1.0)
    pool = APPOStagingPool(capacity=2)
    pool.stage(old, 0)
    merged = pool.stage(new, 1)
    assert merged is not None
    learner = make_learner(actor, critic, cfg)
    result, metrics = learner(agent, merged, jnp.asarray(2))
    assert bool(metrics["appo_accepted"])
    assert int(metrics["appo_policy_lag"]) == 2
    assert int(metrics["appo_policy_lag_min"]) == 1
    assert float(metrics["appo_policy_lag_mean"]) == 1.5
    assert int(metrics["appo_learner_batch_size"]) == 12
    assert float(metrics["appo_behavior_logprob_error"]) < 1e-5
    assert 0 < float(metrics["appo_effective_sample_fraction_min_lag_group"]) <= 1
    assert float(metrics["appo_behavior_reference_kl_max_lag_group"]) >= float(
        metrics["appo_behavior_reference_kl"]
    )
    _assert_equal(result.actor_norm, new.next_actor_norm)
    # A single stale/future environment must reject the entire staged batch.
    for versions in (jnp.array([-1, 0, 1, 1]), jnp.array([0, 0, 1, 3])):
        bad = merged.replace(behavior_version=versions)
        unchanged, rejected = learner(agent, bad, jnp.asarray(2))
        _assert_equal(unchanged, agent)
        assert bool(rejected["appo_dropped_lag"])
        assert not bool(rejected["appo_accepted"])


def test_fresh_segment_cannot_hide_an_incompatible_replay_distribution() -> None:
    cfg = {
        "hidden_dims": [4],
        "ppo_variant": "rsl_reference",
        "normalization_timing": "online",
        "num_minibatches": 2,
        "update_epochs": 1,
        "appo_max_behavior_kl": 1.5,
    }
    agent, actor, critic = make_agent(13, 2, 3, cfg)
    params = {
        **agent.train.params,
        "actor": jax.tree.map(jnp.zeros_like, agent.train.params["actor"]),
    }
    agent = agent.replace(train=agent.train.replace(params=params))
    old, new = _batch(0, 0), _batch(1, 0)
    means = jnp.ones_like(old.transitions.means)
    old = old.replace(
        transitions=old.transitions._replace(
            means=means,
            logprob=gaussian_logprob(means, old.behavior_logstd, old.transitions.actions),
        )
    )
    pool = APPOStagingPool(capacity=2)
    pool.stage(old, 0)
    merged = pool.stage(new, 1)
    learner = make_learner(actor, critic, cfg)
    result, metrics = learner(agent, merged, jnp.asarray(2))
    _assert_equal(result, agent)
    np.testing.assert_allclose(metrics["appo_behavior_reference_kl"], 1.0)
    np.testing.assert_allclose(metrics["appo_behavior_reference_kl_max_lag_group"], 2.0)
    assert bool(metrics["appo_dropped_behavior_kl"])
    assert not bool(metrics["appo_accepted"])


def test_invalid_merge_does_not_poison_a_valid_staging_pool() -> None:
    pool = APPOStagingPool(capacity=2)
    first = _batch(0, 1)
    pool.stage(first, 0)
    bad = _batch(1, 2)
    bad = bad.replace(transitions=jax.tree.map(lambda value: value[:2], bad.transitions))
    with pytest.raises(ValueError, match="same horizon"):
        pool.stage(bad, 1)
    assert pool.active_count == 1
    assert pool.source_versions == (0,)
    assert pool.stage(_batch(1, 2), 1) is not None


@pytest.mark.parametrize("capacity", [0, 3])
def test_only_one_two_segment_staging_capacities_are_supported(capacity: int) -> None:
    with pytest.raises(ValueError, match="capacity"):
        APPOStagingPool(capacity=capacity)
