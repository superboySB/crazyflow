"""Owned immutable APPO replay staging on one learner device.

Recent unrolls are independent trajectories merged along the environment axis.
Only stored behavior inputs are replayed; normalization counts never increase
because a trajectory was used again. The newest segment supplies deployment
moments, while every environment retains its true behavior std and version.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from crazyflow.tof.appo import APPOBatch


@dataclasses.dataclass(frozen=True)
class _Entry:
    batch: APPOBatch
    versions: tuple[int, ...]
    horizon: int
    worlds: int


def _entry(batch: APPOBatch) -> _Entry:
    rewards = batch.transitions.rewards
    if rewards.ndim != 2 or min(rewards.shape) < 1:
        raise ValueError("APPO staging rewards must have nonempty [time, environment] axes")
    horizon, worlds = rewards.shape
    versions = np.asarray(jax.device_get(batch.behavior_version))
    if not np.issubdtype(versions.dtype, np.integer):
        raise ValueError("APPO behavior versions must be integers")
    if versions.ndim == 0:
        versions = np.full(worlds, int(versions), dtype=np.int64)
    if versions.shape != (worlds,):
        raise ValueError("APPO behavior versions must be scalar or one per environment")
    actions = batch.transitions.actions
    if actions.ndim != 3 or actions.shape[:2] != (horizon, worlds):
        raise ValueError("APPO staging actions must have [time, environment, action] axes")
    if batch.behavior_logstd.shape not in ((actions.shape[-1],), (worlds, actions.shape[-1])):
        raise ValueError("APPO behavior logstd must be shared or one vector per environment")
    for name in batch.transitions._fields:
        value = getattr(batch.transitions, name)
        if value is None:
            if name not in ("next_values", "timeout"):
                raise ValueError(f"APPO staging requires {name}")
            continue
        expected_time = (1, horizon) if name == "next_critic_obs" else (horizon,)
        if value.ndim < 2 or value.shape[0] not in expected_time or value.shape[1] != worlds:
            raise ValueError(f"APPO staging {name} has incompatible time/environment axes")
    if len(batch.transitions.obs.devices()) != 1:
        raise ValueError("APPO staging requires one device per trial")
    return _Entry(batch, tuple(int(value) for value in versions), horizon, worlds)


def _merge(entries: list[_Entry]) -> APPOBatch:
    if len(entries) == 1:
        return entries[0].batch
    latest = entries[-1]
    dimensions = (latest.horizon, latest.worlds)
    device = latest.batch.transitions.obs.devices()
    for entry in entries:
        if (entry.horizon, entry.worlds) != dimensions:
            raise ValueError("APPO staging segments must have the same horizon/environment count")
        if entry.batch.transitions.obs.devices() != device:
            raise ValueError("APPO staging segments must share one device")
    all_packed = all(entry.batch.transitions.next_critic_obs.shape[0] == 1 for entry in entries)
    fields: dict[str, Any] = {}
    for name in latest.batch.transitions._fields:
        values = [getattr(entry.batch.transitions, name) for entry in entries]
        if name == "next_values" and any(value is None for value in values):
            # Behavior bootstrap inference is deliberately omitted by APPO;
            # every value target is recomputed by the current learner critic.
            fields[name] = None
            continue
        if name == "timeout":
            values = [
                jnp.zeros_like(entry.batch.transitions.done) if value is None else value
                for entry, value in zip(entries, values, strict=True)
            ]
        if name == "next_critic_obs" and not all_packed:
            values = [
                jnp.concatenate((entry.batch.transitions.critic_obs[1:], value), axis=0)
                if value.shape[0] == 1 and entry.horizon > 1
                else value
                for entry, value in zip(entries, values, strict=True)
            ]
        fields[name] = jnp.concatenate(values, axis=1)
    logstd = jnp.concatenate(
        [
            jnp.broadcast_to(
                entry.batch.behavior_logstd,
                (entry.worlds, entry.batch.transitions.actions.shape[-1]),
            )
            for entry in entries
        ],
        axis=0,
    )
    versions = jnp.concatenate(
        [jnp.asarray(entry.versions, jnp.int32) for entry in entries], axis=0
    )
    # replace retains all four normalizer objects from the newest segment.
    return latest.batch.replace(
        transitions=latest.batch.transitions._replace(**fields),
        behavior_logstd=logstd,
        behavior_version=versions,
    )


class APPOStagingPool:
    """Retain the newest one/two version-safe immutable rollout segments.

    Entries are pruned as complete unrolls if any environment is outside the
    policy-lag bound. ``stage`` returns None when no valid entry remains.
    Clearing staging on resume is supported; its contents are separate from
    the committed sampler/learner checkpoint and must not be called an exact
    replay-state restoration.
    """

    def __init__(self, capacity: int = 1, max_policy_lag: int = 2) -> None:
        if capacity not in (1, 2):
            raise ValueError("APPO staging capacity must be 1 or 2")
        if max_policy_lag < 0:
            raise ValueError("APPO staging max_policy_lag must be nonnegative")
        self.capacity = capacity
        self.max_policy_lag = max_policy_lag
        self._entries: list[_Entry] = []
        self.dropped_stale = 0
        self.dropped_future = 0
        self.evicted_capacity = 0

    @property
    def active_count(self) -> int:
        """Number of retained source segments, excluding rejected old entries."""
        return len(self._entries)

    @property
    def source_versions(self) -> tuple[int, ...]:
        """Conservative oldest behavior version in each source segment."""
        return tuple(min(entry.versions) for entry in self._entries)

    @property
    def source_version_ranges(self) -> tuple[tuple[int, int], ...]:
        """Actual minimum/maximum behavior versions in each source segment."""
        return tuple((min(entry.versions), max(entry.versions)) for entry in self._entries)

    @property
    def merged_batch_size(self) -> int:
        """Time/environment sample count, including replayed segments once."""
        return sum(entry.horizon * entry.worlds for entry in self._entries)

    def prune(self, learner_version: int) -> int:
        """Remove stale/future entries without mutating retained source arrays."""
        retained = []
        removed = 0
        for entry in self._entries:
            if max(entry.versions) > learner_version:
                self.dropped_future += 1
            elif learner_version - min(entry.versions) > self.max_policy_lag:
                self.dropped_stale += 1
            else:
                retained.append(entry)
                continue
            removed += 1
        self._entries = retained
        return removed

    def stage(self, batch: APPOBatch, learner_version: int) -> APPOBatch | None:
        """Append a fresh segment and return a version-safe merged learner batch."""
        entry = _entry(batch)
        self.prune(learner_version)
        if max(entry.versions) > learner_version:
            self.dropped_future += 1
        elif learner_version - min(entry.versions) > self.max_policy_lag:
            self.dropped_stale += 1
        else:
            candidate = [*self._entries, entry]
            evict = len(candidate) > self.capacity
            if evict:
                candidate.pop(0)
            merged = _merge(candidate)
            self._entries = candidate
            if evict:
                self.evicted_capacity += 1
            return merged
        return _merge(self._entries) if self._entries else None
