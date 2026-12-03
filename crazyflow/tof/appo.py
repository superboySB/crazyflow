"""JAX APPO learner with immutable behavior batches and IMPACT correction.

The actor owns physics, its RNG and sequential observation moments. A learner
consumes a versioned batch without collecting another rollout. The actor inputs
stored in a batch are the *exact* inputs that produced its behavior log-probs;
normalizers never change those inputs during learning. A reference policy is
frozen at the beginning of each accepted batch, as in UniLab's default hard
target update every learner iteration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct

from crazyflow.tof.policy import Moments, gaussian_logprob

if TYPE_CHECKING:
    from collections.abc import Callable

    from crazyflow.tof.policy import MLP
    from crazyflow.tof.train import Agent, Transition


@struct.dataclass
class APPOBatch:
    """A rollout plus the immutable policy/normalizer metadata that generated it."""

    transitions: Any
    behavior_logstd: jax.Array
    behavior_version: jax.Array
    actor_norm: Moments
    critic_norm: Moments
    next_actor_norm: Moments
    next_critic_norm: Moments


class VTraceTargets(NamedTuple):
    """Stopped value/PG targets and the uncapped behavior importance ratios."""

    values: jax.Array
    advantages: jax.Array
    rho: jax.Array


def vtrace_targets(
    rewards: jax.Array,
    values: jax.Array,
    next_values: jax.Array,
    done: jax.Array,
    reference_logprob: jax.Array,
    behavior_logprob: jax.Array,
    *,
    gamma: float = 0.99,
    trace_lambda: float = 1.0,
    rho_clip: float = 1.0,
    c_clip: float = 1.0,
    pg_rho_clip: float = 1.0,
    bootstrap_mask: jax.Array | None = None,
) -> VTraceTargets:
    """Compute reset-safe V-trace on time-major trajectories.

    ``done`` always cuts the trace across a simulator reset. An explicit
    ``bootstrap_mask`` can retain a time-limit terminal observation's value;
    by default every done transition has zero bootstrap. For the task's RSL
    current-value timeout convention, callers compensate the timeout reward
    before entering this function and keep the default mask.

    The default trace lambda is 1, matching UniLab's actual V-trace recursion
    (its inherited PPO ``lam`` setting is not used by that implementation).
    """
    log_rho = reference_logprob - behavior_logprob
    # Clip in log space before exp: arbitrarily unlikely behavior actions must
    # not overflow even though all three algorithmic weights are capped.
    rho_bar = jnp.exp(jnp.minimum(log_rho, jnp.log(rho_clip)))
    cs = jnp.exp(jnp.minimum(log_rho, jnp.log(c_clip)))
    pg_rho = jnp.exp(jnp.minimum(log_rho, jnp.log(pg_rho_clip)))
    rho = jnp.exp(jnp.clip(log_rho, -60.0, 60.0))
    continuation = 1.0 - done.astype(values.dtype)
    bootstrap = continuation if bootstrap_mask is None else bootstrap_mask.astype(values.dtype)
    deltas = rho_bar * (rewards + gamma * bootstrap * next_values - values)

    def backward(carry: jax.Array, row: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        delta, trace, continuing = row
        carry = delta + gamma * trace_lambda * continuing * trace * carry
        return carry, carry

    _, corrections = jax.lax.scan(
        backward, jnp.zeros_like(values[0]), (deltas, cs, continuation), reverse=True
    )
    targets = values + corrections
    shifted_targets = jnp.concatenate((targets[1:], next_values[-1:]), axis=0)
    # On a reset the shifted target belongs to a different episode. A timeout
    # with explicit bootstrap uses its own terminal next_value instead.
    next_targets = jnp.where(done, next_values, shifted_targets)
    pg_advantages = pg_rho * (rewards + gamma * bootstrap * next_targets - values)
    return jax.tree.map(jax.lax.stop_gradient, VTraceTargets(targets, pg_advantages, rho))


def clipped_appo_ratio(
    current_logprob: jax.Array, reference_logprob: jax.Array, behavior_logprob: jax.Array
) -> jax.Array:
    """Return UniLab/IMPACT's pi_current / max(pi_behavior, pi_reference).

    Only the current policy receives gradients. The final exponent guard keeps
    the calculation finite on inputs that the batch numerical guard rejects.
    This is different from clipping a plain current/behavior PPO ratio.
    """
    denominator = jax.lax.stop_gradient(jnp.maximum(reference_logprob, behavior_logprob))
    return jnp.exp(jnp.clip(current_logprob - denominator, -60.0, 60.0))


def _logstd(params: Any) -> jax.Array:
    return jnp.log(params["std"]) if "std" in params else jnp.clip(params["logstd"], -5.0, 2.0)


def _tree_finite(tree: Any) -> jax.Array:
    leaves = jax.tree.leaves(tree)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))


def _normalizers_valid(batch: APPOBatch) -> jax.Array:
    norms = (batch.actor_norm, batch.critic_norm, batch.next_actor_norm, batch.next_critic_norm)
    return jnp.all(
        jnp.stack(
            [_tree_finite(norm) & jnp.all(norm.var >= 0) & (norm.count >= 0) for norm in norms]
        )
    )


def _gaussian_kl_per_sample(
    old_mean: jax.Array, old_logstd: jax.Array, mean: jax.Array, logstd: jax.Array
) -> jax.Array:
    return jnp.sum(
        logstd
        - old_logstd
        + (jnp.exp(2 * old_logstd) + jnp.square(old_mean - mean)) * jnp.exp(-2 * logstd) / 2
        - 0.5,
        axis=-1,
    )


def _normalize_advantages(advantage: jax.Array) -> jax.Array:
    # The complete accepted batch forms one population; no minibatch-dependent
    # recentering. Guard a one-element batch and constant advantages.
    count = advantage.size
    variance = jnp.sum(jnp.square(advantage - advantage.mean())) / max(count - 1, 1)
    return (advantage - advantage.mean()) / (jnp.sqrt(variance) + 1e-8)


def make_learner(
    actor: MLP, critic: MLP, cfg: dict[str, Any]
) -> Callable[..., tuple[Agent, dict[str, jax.Array]]]:
    """Build an independently jitted APPO learner; never run physics in this JIT.

    ``learner_version`` counts accepted full-batch updates, not Adam minibatches.
    Rejected stale, future-version or nonfinite batches leave the complete
    learner (including Adam, RNG, learning rate and normalization) unchanged.
    Per-minibatch numerical failures roll back the complete batch atomically.
    The actual final policy must also meet the full-batch KL budget. An optional
    fourth scalar argument caps adaptive learning rates during a retry; rejected
    updates return a rate suggestion without modifying any input agent state.
    """
    online = cfg.get("normalization_timing", "online") == "online"
    epochs = int(cfg.get("update_epochs", cfg.get("epochs", 5)))
    minibatches = int(cfg.get("num_minibatches", 16))
    if epochs < 1 or minibatches < 1:
        raise ValueError("APPO update_epochs and num_minibatches must be positive")
    gamma = float(cfg.get("gamma", 0.99))
    trace_lambda = float(cfg.get("appo_vtrace_lambda", 1.0))
    rho_clip = float(cfg.get("appo_rho_clip", 1.0))
    c_clip = float(cfg.get("appo_c_clip", 1.0))
    pg_rho_clip = float(cfg.get("appo_pg_rho_clip", rho_clip))
    clip = float(cfg.get("clip_coef", cfg.get("clip", 0.2)))
    entropy_coef = float(cfg.get("entropy_coef", 0.005))
    value_coef = float(cfg.get("value_coef", 1.0))
    desired_kl = float(cfg.get("desired_kl", 0.01))
    max_lag = int(cfg.get("appo_max_policy_lag", 2))
    max_behavior_kl = float(cfg.get("appo_max_behavior_kl", 1.0))
    max_logprob_error = float(cfg.get("appo_max_logprob_error", 1e-3))
    max_update_kl = float(cfg.get("appo_max_update_kl", max(10 * desired_kl, 0.1)))
    minimum_lr = float(cfg.get("appo_min_learning_rate", 1e-5))
    maximum_lr = float(cfg.get("appo_max_learning_rate", 1e-2))
    std_low, std_high = cfg.get("action_std_min"), cfg.get("action_std_max")
    if (std_low is None) != (std_high is None):
        raise ValueError("action_std_min and action_std_max must be specified together")
    if std_low is not None and not 0 < float(std_low) <= float(std_high):
        raise ValueError("action_std bounds require 0 < min <= max")
    finite_values = (
        gamma,
        trace_lambda,
        rho_clip,
        c_clip,
        pg_rho_clip,
        clip,
        entropy_coef,
        value_coef,
        desired_kl,
        max_behavior_kl,
        max_logprob_error,
        max_update_kl,
        minimum_lr,
        maximum_lr,
    )
    if not all(np.isfinite(value) for value in finite_values):
        raise ValueError("APPO learner coefficients must be finite")
    if not 0 <= gamma <= 1 or not 0 <= trace_lambda <= 1:
        raise ValueError("APPO gamma and vtrace lambda must lie in [0, 1]")
    if not 0 < c_clip <= rho_clip or pg_rho_clip <= 0:
        raise ValueError("APPO importance caps require 0 < c_clip <= rho_clip and pg_rho_clip > 0")
    if max_lag < 0 or max_behavior_kl <= 0 or max_update_kl <= 0:
        raise ValueError("APPO lag must be nonnegative and KL guards positive")
    if max_logprob_error <= 0:
        raise ValueError("APPO behavior logprob error tolerance must be positive")
    if not 0 < minimum_lr <= maximum_lr or not 0 < clip < 1:
        raise ValueError("APPO requires 0 < minimum_lr <= maximum_lr and 0 < clip_coef < 1")

    def learn(
        agent: Agent,
        batch: APPOBatch,
        learner_version: jax.Array,
        learning_rate_cap: jax.Array | None = None,
    ) -> tuple[Agent, dict[str, jax.Array]]:
        transitions: Transition = batch.transitions
        horizon, worlds = transitions.rewards.shape
        batch_size = horizon * worlds
        rate_cap = jnp.asarray(
            maximum_lr if learning_rate_cap is None else learning_rate_cap, jnp.float32
        )
        if rate_cap.shape != ():
            raise ValueError("APPO learning_rate_cap must be scalar")
        if batch_size % minibatches:
            raise ValueError("APPO rollout size must be divisible by num_minibatches")
        if transitions.next_critic_obs is None:
            raise ValueError("APPO requires exact next_critic_obs for current-critic V-trace")
        behavior_versions = jnp.asarray(batch.behavior_version, jnp.int32)
        if behavior_versions.shape not in ((), (worlds,)):
            raise ValueError("APPO behavior versions must be scalar or one per environment")
        if batch.behavior_logstd.shape not in (
            (transitions.actions.shape[-1],),
            (worlds, transitions.actions.shape[-1]),
        ):
            raise ValueError("APPO behavior logstd must be shared or one vector per environment")
        lags = jnp.asarray(learner_version, jnp.int32) - behavior_versions
        lag = jnp.max(lags)
        lag_ok = jnp.all((lags >= 0) & (lags <= max_lag))
        behavior_logprob = gaussian_logprob(
            transitions.means, batch.behavior_logstd, transitions.actions
        )
        behavior_error = jnp.max(jnp.abs(behavior_logprob - transitions.logprob))
        behavior_consistent = jnp.isfinite(behavior_error) & (behavior_error <= max_logprob_error)
        finite = (
            _tree_finite(transitions)
            & _tree_finite((agent.train.params, agent.train.opt_state, agent.lr))
            & _tree_finite(batch.behavior_logstd)
            & _normalizers_valid(batch)
            & jnp.all(jnp.exp(_logstd(agent.train.params)) > 0)
            & jnp.isfinite(rate_cap)
            & (rate_cap >= minimum_lr)
            & (rate_cap <= maximum_lr)
            & (agent.lr >= 0)
        )
        if online:
            # One sequential actor owns these moments. Accepted queue entries
            # must never move the deployment normalizer backwards in time.
            finite &= batch.next_actor_norm.count >= agent.actor_norm.count
            finite &= batch.next_critic_norm.count >= agent.critic_norm.count
            finite &= batch.next_actor_norm.count >= batch.actor_norm.count
            finite &= batch.next_critic_norm.count >= batch.critic_norm.count
        initial_std = jnp.exp(_logstd(agent.train.params))
        empty = {
            "losses": jnp.zeros(4, jnp.float32),
            "lr": agent.lr,
            "action_std": initial_std.mean(),
            "action_std_channels": initial_std,
            "minimum_action_std": initial_std.min(),
            "finite_parameters": _tree_finite(agent.train.params),
            "appo_accepted": jnp.array(False),
            "appo_policy_lag": lag,
            "appo_policy_lag_min": jnp.min(lags),
            "appo_policy_lag_mean": jnp.mean(lags.astype(jnp.float32)),
            "appo_learner_batch_size": jnp.asarray(batch_size, jnp.int32),
            "appo_dropped_lag": ~lag_ok,
            "appo_dropped_nonfinite": ~finite,
            "appo_dropped_behavior_kl": jnp.array(False),
            "appo_dropped_behavior_logprob": ~behavior_consistent,
            "appo_dropped_update_kl": jnp.array(False),
            "appo_retry_learning_rate": agent.lr,
            "appo_learning_rate_cap": jnp.where(jnp.isfinite(rate_cap), rate_cap, 0.0),
            "appo_update_kl_limit": jnp.asarray(max_update_kl, jnp.float32),
            "appo_behavior_logprob_error": jnp.where(
                jnp.isfinite(behavior_error), behavior_error, jnp.finfo(jnp.float32).max
            ),
            "appo_behavior_reference_kl": jnp.array(0.0),
            "appo_behavior_reference_kl_max_lag_group": jnp.array(0.0),
            "appo_reference_kl": jnp.array(0.0),
            "appo_final_behavior_kl": jnp.array(0.0),
            "appo_importance_rho_mean": jnp.array(0.0),
            "appo_importance_rho_max": jnp.array(0.0),
            "appo_rho_clipped_mean": jnp.array(0.0),
            "appo_c_mean": jnp.array(0.0),
            "appo_rho_clip_fraction": jnp.array(0.0),
            "appo_effective_sample_fraction": jnp.array(0.0),
            "appo_effective_sample_fraction_min_lag_group": jnp.array(0.0),
            "appo_ppo_clip_fraction": jnp.array(0.0),
            "appo_ratio_mean": jnp.array(0.0),
            "appo_vtrace_target_mean": jnp.array(0.0),
            "appo_vtrace_advantage_mean": jnp.array(0.0),
            "appo_vtrace_correction_abs": jnp.array(0.0),
            "appo_optimizer_steps": jnp.array(0, jnp.int32),
            "appo_kl_stopped": jnp.array(False),
            "appo_gradient_norm": jnp.array(0.0),
        }

        def update(_: None) -> tuple[Agent, dict[str, jax.Array]]:
            obs = transitions.obs if online else batch.actor_norm.normalize(transitions.obs)
            critic_obs = (
                transitions.critic_obs
                if online
                else batch.critic_norm.normalize(transitions.critic_obs)
            )
            next_critic_obs = (
                transitions.next_critic_obs
                if online
                else batch.critic_norm.normalize(transitions.next_critic_obs)
            )
            if next_critic_obs.shape[0] == 1 and horizon > 1:
                # For reference timeout semantics, intermediate bootstrap
                # inputs are exactly the next stored critic inputs. Send only
                # the final bootstrap instead of duplicating the entire
                # privileged observation tensor in every queued batch.
                next_critic_obs = jnp.concatenate((critic_obs[1:], next_critic_obs), axis=0)
            # Freeze reference distributions and targets for all optimization
            # epochs. A batch never uses the behavior critic as its value target.
            reference_mean = actor.apply(agent.train.params["actor"], obs)
            reference_logstd = _logstd(agent.train.params)
            reference_logprob = gaussian_logprob(
                reference_mean, reference_logstd, transitions.actions
            )
            values = critic.apply(agent.train.params["critic"], critic_obs)[..., 0]
            next_values = critic.apply(agent.train.params["critic"], next_critic_obs)[..., 0]
            rewards = transitions.rewards
            if transitions.timeout is not None:
                # Keep the existing RSL current-value timeout convention while
                # replacing its stale behavior value by the reference value.
                rewards = rewards + gamma * transitions.timeout * (values - transitions.values)
            targets = vtrace_targets(
                rewards,
                values,
                next_values,
                transitions.done,
                reference_logprob,
                transitions.logprob,
                gamma=gamma,
                trace_lambda=trace_lambda,
                rho_clip=rho_clip,
                c_clip=c_clip,
                pg_rho_clip=pg_rho_clip,
            )
            advantage = _normalize_advantages(targets.advantages)
            behavior_kl_samples = _gaussian_kl_per_sample(
                transitions.means, batch.behavior_logstd, reference_mean, reference_logstd
            )
            behavior_kl = behavior_kl_samples.mean()
            target_finite = _tree_finite(
                (reference_mean, reference_logprob, values, targets, advantage, behavior_kl)
            )
            weights = jnp.minimum(targets.rho, rho_clip)
            # Inspect actual behavior-age populations separately: a fresh
            # segment must not conceal a severely shifted replay segment in a
            # single pooled mean/ESS statistic.
            ages = jnp.arange(max_lag + 1)[:, None]
            age_membership = ages == jnp.broadcast_to(lags, (worlds,))[None, :]
            age_worlds = age_membership.sum(axis=1)
            age_kl = (age_membership * behavior_kl_samples.mean(axis=0)).sum(axis=1)
            age_kl /= jnp.maximum(age_worlds, 1)
            maximum_age_kl = age_kl.max()
            age_weight_sum = (age_membership * weights.sum(axis=0)).sum(axis=1)
            age_weight_square_sum = (age_membership * jnp.square(weights).sum(axis=0)).sum(axis=1)
            age_ess = jnp.square(age_weight_sum) / (
                horizon * age_worlds * age_weight_square_sum + 1e-8
            )
            minimum_age_ess = jnp.where(age_worlds > 0, age_ess, 1.0).min()
            distribution_ok = maximum_age_kl <= max_behavior_kl
            diagnostics = {
                "appo_behavior_reference_kl": behavior_kl,
                "appo_behavior_reference_kl_max_lag_group": maximum_age_kl,
                "appo_importance_rho_mean": targets.rho.mean(),
                "appo_importance_rho_max": targets.rho.max(),
                "appo_rho_clipped_mean": weights.mean(),
                "appo_c_mean": jnp.minimum(targets.rho, c_clip).mean(),
                "appo_rho_clip_fraction": jnp.mean(targets.rho > rho_clip),
                "appo_effective_sample_fraction": jnp.square(weights.sum())
                / (batch_size * jnp.square(weights).sum() + 1e-8),
                "appo_effective_sample_fraction_min_lag_group": minimum_age_ess,
                "appo_vtrace_target_mean": targets.values.mean(),
                "appo_vtrace_advantage_mean": targets.advantages.mean(),
                "appo_vtrace_correction_abs": jnp.abs(targets.values - values).mean(),
                "appo_dropped_behavior_kl": ~distribution_ok,
                "appo_dropped_nonfinite": ~target_finite,
            }
            data = (
                obs,
                critic_obs,
                transitions.actions,
                transitions.logprob,
                reference_logprob,
                reference_mean,
                values,
                advantage,
                targets.values,
            )
            flat = jax.tree.map(lambda x: x.reshape((batch_size, *x.shape[2:])), data)

            def optimize(_: None) -> tuple[Agent, dict[str, jax.Array]]:
                def epoch(carry: tuple[Any, ...], _: None) -> tuple[tuple[Any, ...], jax.Array]:
                    train, key, lr, healthy, stopped = carry
                    key, shuffle_key = jax.random.split(key)
                    indices = jax.random.permutation(shuffle_key, batch_size).reshape(
                        (minibatches, -1)
                    )

                    def active_step(carry: tuple[Any, ...], indices: jax.Array) -> tuple[Any, ...]:
                        train, lr, healthy, stopped = carry
                        (
                            features,
                            critic_features,
                            actions,
                            behavior_logprob,
                            old_logprob,
                            old_mean,
                            old_value,
                            adv,
                            target,
                        ) = (x[indices] for x in flat)

                        def loss_fn(params: Any) -> tuple[jax.Array, jax.Array]:
                            mean = actor.apply(params["actor"], features)
                            logstd = _logstd(params)
                            logprob = gaussian_logprob(mean, logstd, actions)
                            ratio = clipped_appo_ratio(logprob, old_logprob, behavior_logprob)
                            policy_loss = -jnp.mean(
                                jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv)
                            )
                            value = critic.apply(params["critic"], critic_features)[..., 0]
                            clipped_value = old_value + jnp.clip(value - old_value, -clip, clip)
                            value_loss = jnp.mean(
                                jnp.maximum(
                                    jnp.square(value - target), jnp.square(clipped_value - target)
                                )
                            )
                            entropy = jnp.sum(logstd + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
                            kl = jnp.mean(
                                _gaussian_kl_per_sample(old_mean, reference_logstd, mean, logstd)
                            )
                            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
                            statistics = jnp.array(
                                [
                                    policy_loss,
                                    value_loss,
                                    entropy,
                                    kl,
                                    jnp.mean(jnp.abs(ratio - 1) > clip),
                                    ratio.mean(),
                                ]
                            )
                            return loss, statistics

                        (loss, stats), gradients = jax.value_and_grad(loss_fn, has_aux=True)(
                            train.params
                        )
                        grad_norm = optax.tree.norm(gradients)
                        finite_step = _tree_finite((loss, stats, gradients, grad_norm))
                        stopped = stopped | (stats[3] > max_update_kl)
                        next_lr = lr
                        if desired_kl > 0:
                            next_lr = jnp.where(
                                stats[3] > 2 * desired_kl,
                                jnp.maximum(minimum_lr, lr / 1.5),
                                jnp.where(
                                    # The first minibatch is the unchanged
                                    # reference policy. Its tiny positive
                                    # roundoff KL cannot justify rate growth.
                                    (stats[3] < desired_kl / 2)
                                    & (stats[3] > 1e-6)
                                    & (train.step > agent.train.step),
                                    jnp.minimum(rate_cap, lr * 1.5),
                                    lr,
                                ),
                            )
                        next_lr = jnp.minimum(next_lr, rate_cap)
                        updates, opt_state = train.tx.update(
                            gradients, train.opt_state, train.params
                        )
                        params = optax.apply_updates(
                            train.params, jax.tree.map(lambda x: x * next_lr, updates)
                        )
                        if std_low is not None:
                            params = {**params, "std": jnp.clip(params["std"], std_low, std_high)}
                        finite_step &= _tree_finite((params, opt_state, next_lr))
                        finite_step &= jnp.all(jnp.exp(_logstd(params)) > 0)
                        active = healthy & finite_step & ~stopped
                        candidate = train.replace(
                            step=train.step + 1, params=params, opt_state=opt_state
                        )
                        train = jax.lax.cond(active, lambda _: candidate, lambda _: train, None)
                        # A KL stop keeps earlier safe Adam steps. Its rate
                        # reduction must also survive even though this new
                        # candidate is skipped. Numerical failure still rolls
                        # the complete agent back below.
                        lr = jnp.where(healthy & finite_step, next_lr, lr)
                        # A nonfinite candidate invalidates the complete batch,
                        # including earlier Adam steps; KL stopping does not.
                        healthy &= finite_step
                        summary = jnp.concatenate((stats, jnp.array([grad_norm, active])))
                        summary = jnp.where(active, summary, jnp.zeros_like(summary))
                        return (train, lr, healthy, stopped), summary

                    def step(carry: tuple[Any, ...], indices: jax.Array) -> tuple[Any, ...]:
                        return jax.lax.cond(
                            carry[2] & ~carry[3],
                            lambda _: active_step(carry, indices),
                            lambda _: (carry, jnp.zeros(8, jnp.float32)),
                            operand=None,
                        )

                    (train, lr, healthy, stopped), summaries = jax.lax.scan(
                        step, (train, lr, healthy, stopped), indices
                    )
                    return (train, key, lr, healthy, stopped), summaries.sum(axis=0)

                (train, key, lr, healthy, stopped), summaries = jax.lax.scan(
                    epoch,
                    (
                        agent.train,
                        agent.rng,
                        jnp.minimum(agent.lr, rate_cap),
                        jnp.array(True),
                        jnp.array(False),
                    ),
                    None,
                    length=epochs,
                )
                total = summaries.sum(axis=0)
                steps = total[-1].astype(jnp.int32)
                mean = total / jnp.maximum(total[-1], 1)
                accepted = healthy & (steps > 0)
                candidate = agent.replace(
                    train=train,
                    rng=key,
                    lr=lr,
                    actor_norm=batch.next_actor_norm,
                    critic_norm=batch.next_critic_norm,
                )
                provisional = jax.lax.cond(accepted, lambda _: candidate, lambda _: agent, None)
                final_mean = actor.apply(provisional.train.params["actor"], obs)
                final_logstd = _logstd(provisional.train.params)
                final_reference_kl = jnp.mean(
                    _gaussian_kl_per_sample(
                        reference_mean, reference_logstd, final_mean, final_logstd
                    )
                )
                final_behavior_kl = jnp.mean(
                    _gaussian_kl_per_sample(
                        transitions.means, batch.behavior_logstd, final_mean, final_logstd
                    )
                )
                final_values = critic.apply(provisional.train.params["critic"], critic_obs)[..., 0]
                # Finite weights alone do not imply a usable policy/critic.
                # Check actual inference and squared value errors before any
                # candidate can be published to the concurrent sampler.
                final_inference_finite = _tree_finite(
                    (
                        final_mean,
                        final_reference_kl,
                        final_behavior_kl,
                        jnp.square(final_values - targets.values),
                    )
                )
                update_kl_ok = final_reference_kl <= max_update_kl
                rejected_update_kl = accepted & final_inference_finite & ~update_kl_ok
                accepted &= final_inference_finite & update_kl_ok
                result = jax.lax.cond(accepted, lambda _: candidate, lambda _: agent, None)
                std = jnp.exp(_logstd(result.train.params))
                return result, {
                    **empty,
                    **diagnostics,
                    "losses": jnp.where(accepted, mean[:4], jnp.zeros(4)),
                    "lr": result.lr,
                    "action_std": std.mean(),
                    "action_std_channels": std,
                    "minimum_action_std": std.min(),
                    "finite_parameters": _tree_finite(result.train.params),
                    "appo_accepted": accepted,
                    "appo_dropped_nonfinite": ~healthy | ~final_inference_finite,
                    "appo_dropped_update_kl": rejected_update_kl,
                    "appo_retry_learning_rate": jnp.where(
                        rejected_update_kl,
                        jnp.maximum(minimum_lr, jnp.minimum(agent.lr, lr) / 2),
                        agent.lr,
                    ),
                    "appo_reference_kl": jnp.where(final_inference_finite, final_reference_kl, 0.0),
                    "appo_final_behavior_kl": jnp.where(
                        final_inference_finite, final_behavior_kl, 0.0
                    ),
                    "appo_ppo_clip_fraction": mean[4],
                    "appo_ratio_mean": mean[5],
                    "appo_gradient_norm": mean[6],
                    "appo_optimizer_steps": jnp.where(accepted, steps, 0),
                    "appo_kl_stopped": stopped,
                }

            return jax.lax.cond(
                target_finite & distribution_ok,
                optimize,
                lambda _: (agent, {**empty, **diagnostics}),
                operand=None,
            )

        return jax.lax.cond(
            lag_ok & finite & behavior_consistent, update, lambda _: (agent, empty), operand=None
        )

    return jax.jit(learn)
