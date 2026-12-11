"""Differentiable physical BPTT and JAX SuperTrack/SuperMimic actor updates.

BPTT and SuperTrack optimize exactly the same tracking objective; only their
transition function changes. SuperMimic optimizes differentiable imagined
reward plus a terminal state value and separately fits lambda returns.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import optax

from .networks import actor_network, critic_network, normalize
from .ppo import deterministic, optimizer
from .rotations import rotation_angle


def survival_weights(soft_done):
    """Return survival before/after every transition, including exact failures.

    A scan has a finite backward pass even when survival becomes exactly zero;
    no division by cumulative survival is needed.
    """

    def step(alive, done):
        next_alive = alive * (1.0 - done)
        return next_alive, next_alive

    _, after = jax.lax.scan(step, jnp.ones_like(soft_done[0]), soft_done)
    before = jnp.concatenate((jnp.ones_like(after[:1]), after[:-1]), axis=0)
    return before, after


def lambda_returns(reward, soft_done, values, gamma, lam):
    """Detached critic targets; ``values`` contains H+1 state values."""

    def backward(future, item):
        r, done, next_value = item
        target = r + gamma * (1.0 - done) * ((1.0 - lam) * next_value + lam * future)
        return target, target

    _, targets = jax.lax.scan(backward, values[-1], (reward, soft_done, values[1:]), reverse=True)
    return targets


class DifferentiableLearner:
    """Frozen-transition actor gradients and an optional imagined value update."""

    def __init__(self, cfg, task, method, model=None):
        if method not in ("bptt", "supertrack", "supermimic"):
            raise ValueError(f"Unknown differentiable method: {method!r}")
        if method != "bptt" and model is None:
            raise ValueError(f"{method} needs a learned transition")
        self.cfg, self.task, self.method, self.model = cfg, task, method, model
        self.actor, self.value = actor_network(cfg), critic_network(cfg)
        self.actor_opt = optimizer(cfg.actor_lr, cfg.grad_clip)
        self.value_opt = optimizer(cfg.critic_lr, cfg.grad_clip)
        self.weights = jnp.array([2.0 / 0.3, 1.0 / 0.5, 0.5 / 2.0, 0.25 / 4.0])

    def tracking_errors(self, x, f):
        """Official SuperTrack coordinate L1 errors and SO(3) angle."""
        ref = self.task.ref
        return jnp.stack(
            (
                jnp.abs(x[..., :3] - ref["p"][f]).sum(-1),
                rotation_angle(x[..., 3:7], ref["q"][f]),
                jnp.abs(x[..., 7:10] - ref["v"][f]).sum(-1),
                jnp.abs(x[..., 10:13] - ref["w"][f]).sum(-1),
            ),
            axis=-1,
        )

    def rollout(self, params, norm, wm, starts, key):
        """Roll H steps without resetting; checkpoint each transition for BPTT."""
        cfg, task = self.cfg, self.task
        shape = (cfg.horizon,) + starts["prev_a"].shape
        # Official ST uses noisy commands while the previous action and action
        # regularization refer to the deterministic actor. Match that for BPTT.
        noise = (
            cfg.exploration_std * jax.random.normal(key, shape)
            if self.method != "supermimic"
            else jnp.zeros(shape)
        )

        def step(carry, action_noise):
            x, f, previous = carry
            features = task.features(x, f, previous)
            action = deterministic(self.actor, params, norm, features)
            command = task.setpoint(action + action_noise, f)
            x1 = (
                task.physics.step(x, command)
                if self.method == "bptt"
                else self.model.predict(wm, x, command)
            )
            f1 = jnp.minimum(f + 1, task.n_frames - 1)
            reward = task.reward(x1, f1, action, previous)
            done = task.soft_done(x1, f1)
            row = {
                "features": features,
                "next_x": x1,
                "f": f1,
                "action": action,
                "reward": reward,
                "soft_done": done,
                "errors": self.tracking_errors(x1, f1),
            }
            return (x1, f1, action), row

        initial = (starts["x"], starts["f"], starts["prev_a"])
        final, rows = jax.lax.scan(jax.checkpoint(step), initial, noise)
        terminal_features = task.features(*final)
        rows["all_features"] = jnp.concatenate((rows["features"], terminal_features[None]), 0)
        return rows

    def actor_objective(self, params, value_params, norm, wm, starts, key):
        """Return the method's scalar loss and detached-compatible rollout data."""
        cfg = self.cfg
        trajectory = self.rollout(params, norm, wm, starts, key)
        before, after = survival_weights(trajectory["soft_done"])
        if self.method == "supermimic":
            terminal_features = normalize(norm, trajectory["all_features"][-1])
            terminal_value = self.value.apply(value_params, terminal_features).squeeze(-1)
            discount = cfg.gamma ** jnp.arange(cfg.horizon, dtype=jnp.float32)
            returns = (discount[:, None] * before * trajectory["reward"]).sum(0)
            returns = returns + cfg.gamma**cfg.horizon * after[-1] * terminal_value
            loss = -returns.mean()
        else:
            terms = trajectory["errors"].sum(0).mean(0)
            loss = jnp.sum(self.weights * terms) / cfg.horizon
            # Every post-failure imagined step costs st_fail_weight steps of
            # reward mass. The tracking loss itself remains unmasked officially.
            loss = loss + cfg.st_fail_weight * (3.75 / cfg.horizon) * (1.0 - after).sum(0).mean()
            action = trajectory["action"]
            loss = loss + cfg.st_reg * (jnp.square(action).mean() + jnp.abs(action).mean())
        reward_share = (before * trajectory["reward"]).sum(0).mean() / (cfg.horizon * 3.75 * cfg.dt)
        trajectory["reward_share"] = reward_share
        trajectory["survival"] = after[-1].mean()
        return loss, trajectory

    @staticmethod
    def _apply_finite(state, gradients, loss, opt, learning_rate_scale=1.0):
        grad_norm = optax.global_norm(gradients)
        finite = (
            jnp.isfinite(loss)
            & jnp.isfinite(grad_norm)
            & jnp.isfinite(learning_rate_scale)
            & (learning_rate_scale >= 0)
        )

        def apply(current):
            updates, opt_state = opt.update(gradients, current.opt_state, current.params)
            updates = jax.tree.map(lambda delta: learning_rate_scale * delta, updates)
            return current.replace(
                params=optax.apply_updates(current.params, updates), opt_state=opt_state
            )

        return jax.lax.cond(finite, apply, lambda current: current, state), grad_norm, finite

    def fit_value(self, value, norm, trajectory, key):
        """Official detached imagined lambda-return MSE, in shuffled minibatches."""
        cfg = self.cfg
        trajectory = jax.tree.map(jax.lax.stop_gradient, trajectory)
        features = trajectory["all_features"]
        values = self.value.apply(value.params, normalize(norm, features)).squeeze(-1)
        targets = jax.lax.stop_gradient(
            lambda_returns(
                trajectory["reward"], trajectory["soft_done"], values, cfg.gamma, cfg.gae_lambda
            )
        ).reshape(-1)
        features = features[:-1].reshape((-1, features.shape[-1]))
        n = features.shape[0]
        desired = int(getattr(cfg, "critic_minibatches", cfg.ppo_minibatches))
        minibatches = math.gcd(n, desired)

        def minibatch(current, indices):
            inputs = normalize(norm, features[indices])
            target = targets[indices]

            def objective(params):
                prediction = self.value.apply(params, inputs).squeeze(-1)
                return jnp.square(prediction - target).mean()

            loss, gradients = jax.value_and_grad(objective)(current.params)
            current, grad_norm, finite = self._apply_finite(
                current, gradients, loss, self.value_opt
            )
            return current, jnp.stack((loss, grad_norm, finite.astype(jnp.float32)))

        def epoch(current, epoch_key):
            indices = jax.random.permutation(epoch_key, n).reshape((minibatches, -1))
            return jax.lax.scan(minibatch, current, indices)

        value, metrics = jax.lax.scan(epoch, value, jax.random.split(key, cfg.critic_epochs))
        return value, metrics.mean((0, 1))

    def update(self, actor, value, norm, wm, starts, key, actor_lr_scale=1.0):
        """One actor update and, for SuperMimic, the detached critic updates."""
        rollout_key, value_key = jax.random.split(key)

        def objective(params):
            return self.actor_objective(params, value.params, norm, wm, starts, rollout_key)

        (loss, trajectory), gradients = jax.value_and_grad(objective, has_aux=True)(actor.params)
        actor, grad_norm, finite = self._apply_finite(
            actor, gradients, loss, self.actor_opt, actor_lr_scale
        )
        if self.method == "supermimic":
            value, value_metrics = self.fit_value(value, norm, trajectory, value_key)
            value_loss, value_grad_norm, value_finite = value_metrics
        else:
            value_loss, value_grad_norm, value_finite = (
                jnp.array(0.0),
                jnp.array(0.0),
                jnp.array(1.0),
            )
        transitions = self.cfg.horizon * starts["x"].shape[0]
        physical = transitions if self.method == "bptt" else 0
        return (
            actor,
            value,
            {
                "actor_loss": loss,
                "value_loss": value_loss,
                "actor_grad_norm": grad_norm,
                "value_grad_norm": value_grad_norm,
                "imagined_reward": trajectory["reward_share"],
                "survival": trajectory["survival"],
                "actor_update_finite": finite,
                "value_update_finite": value_finite,
                "differentiated_physics_transitions": jnp.array(physical),
                "physics_remat_forward_transitions": jnp.array(physical),
                "model_imagined_transitions": jnp.array(0 if physical else transitions),
            },
        )
