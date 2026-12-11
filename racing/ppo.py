"""Squashed-Gaussian PPO with correct time-limit bootstrapping."""

import math

import jax
import jax.numpy as jnp
import optax
from flax import struct

from racing.networks import actor_network, critic_network, normalize


@struct.dataclass
class PolicyState:
    params: dict
    opt_state: object


@struct.dataclass
class ValueState:
    params: dict
    opt_state: object


def optimizer(lr: float, clip: float):
    return optax.chain(optax.clip_by_global_norm(clip), optax.adam(lr))


def finite_step(state, gradients, loss, opt, learning_rate_scale=1.0):
    """Preserve parameters AND Adam moments when an update is nonfinite.

    The caller still reports the original nonfinite loss/gradient so the run
    fails visibly; a skipped update must not turn a failed run into a success.
    """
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

    updated = jax.lax.cond(finite, apply, lambda current: current, state)
    return updated, grad_norm, finite


def initialize_policy(cfg, key):
    net = actor_network(cfg)
    params = {
        "net": net.init(key, jnp.zeros((1, 77))),
        "log_std": jnp.full((4,), math.log(cfg.exploration_std)),
    }
    return PolicyState(params, optimizer(cfg.actor_lr, cfg.grad_clip).init(params))


def initialize_value(cfg, key):
    net = critic_network(cfg)
    params = net.init(key, jnp.zeros((1, 77)))
    return ValueState(params, optimizer(cfg.critic_lr, cfg.grad_clip).init(params))


def logits(net, params, norm, features):
    return net.apply(params["net"], normalize(norm, features))


def deterministic(net, params, norm, features):
    return jnp.tanh(logits(net, params, norm, features))


def log_probability(z, mean, log_std):
    log_std = jnp.clip(log_std, -4.0, 0.0)
    gaussian = -0.5 * (((z - mean) / jnp.exp(log_std)) ** 2 + 2 * log_std + math.log(2 * math.pi))
    # Stable log(1-tanh(z)^2); this also makes saved action densities well defined.
    jacobian = 2 * (math.log(2.0) - z - jax.nn.softplus(-2 * z))
    return (gaussian - jacobian).sum(-1)


def sample_action(net, params, norm, features, key):
    mean = logits(net, params, norm, features)
    std = jnp.exp(jnp.clip(params["log_std"], -4.0, 0.0))
    z = mean + std * jax.random.normal(key, mean.shape)
    return jnp.tanh(z), z, log_probability(z, mean, params["log_std"])


def gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    """Bootstrap time limits from the actual terminal observation, stop recursion at resets."""
    delta = rewards + gamma * (~terminated) * next_values - values

    def backward(acc, row):
        d, terminal, timeout = row
        acc = d + gamma * lam * (~(terminal | timeout)) * acc
        return acc, acc

    _, advantage = jax.lax.scan(
        backward, jnp.zeros_like(delta[0]), (delta, terminated, truncated), reverse=True
    )
    return advantage, advantage + values


class PPO:
    """The only method that trains the exploration scale and uses a clipped policy ratio."""

    def __init__(self, cfg, task):
        self.cfg, self.task = cfg, task
        self.actor, self.value = actor_network(cfg), critic_network(cfg)
        self.actor_opt = optimizer(cfg.actor_lr, cfg.grad_clip)
        self.value_opt = optimizer(cfg.critic_lr, cfg.grad_clip)

    def update(self, actor, value, norm, rollout, key, actor_lr_scale=1.0):
        cfg = self.cfg
        obs = rollout["obs"]
        nxt = rollout["next_obs"]
        shape = obs.shape[:2]
        values = self.value.apply(value.params, normalize(norm, obs)).squeeze(-1)
        next_values = self.value.apply(value.params, normalize(norm, nxt)).squeeze(-1)
        advantage, returns = gae(
            rollout["reward"],
            values,
            next_values,
            rollout["bootstrap_terminal"],
            rollout["truncated"],
            cfg.gamma,
            cfg.gae_lambda,
        )
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        n = shape[0] * shape[1]
        batch = {
            "obs": obs.reshape(n, -1),
            "z": rollout["z"].reshape(n, 4),
            "logp": rollout["logp"].reshape(n),
            "adv": advantage.reshape(n),
            "returns": returns.reshape(n),
            "old_value": values.reshape(n),
        }
        batch = jax.tree.map(jax.lax.stop_gradient, batch)

        def minibatch(carry, indices):
            pi, val = carry
            b = jax.tree.map(lambda a: a[indices], batch)

            def policy_loss(params):
                mean = logits(self.actor, params, norm, b["obs"])
                lp = log_probability(b["z"], mean, params["log_std"])
                ratio = jnp.exp(lp - b["logp"])
                clipped = jnp.clip(ratio, 1 - cfg.ppo_clip, 1 + cfg.ppo_clip)
                # Gaussian base entropy is an explicit regularizer; the ratio uses squashed density.
                entropy = (
                    jnp.clip(params["log_std"], -4.0, 0.0) + 0.5 * math.log(2 * math.pi * math.e)
                ).sum()
                loss = (
                    -jnp.minimum(ratio * b["adv"], clipped * b["adv"]).mean()
                    - cfg.entropy_coef * entropy
                )
                return loss, ((b["logp"] - lp).mean(), entropy)

            (ploss, (kl, entropy)), pg = jax.value_and_grad(policy_loss, has_aux=True)(pi.params)
            pi, pgrad, pfinite = finite_step(pi, pg, ploss, self.actor_opt, actor_lr_scale)

            def value_loss(params):
                pred = self.value.apply(params, normalize(norm, b["obs"])).squeeze(-1)
                return 0.5 * jnp.mean((pred - b["returns"]) ** 2)

            vloss, vg = jax.value_and_grad(value_loss)(val.params)
            val, vgrad, vfinite = finite_step(val, vg, vloss, self.value_opt)
            return (pi, val), jnp.array(
                [
                    ploss,
                    vloss,
                    pgrad,
                    vgrad,
                    kl,
                    entropy,
                    pfinite.astype(jnp.float32),
                    vfinite.astype(jnp.float32),
                ]
            )

        def epoch(carry, epoch_key):
            indices = jax.random.permutation(epoch_key, n).reshape(cfg.ppo_minibatches, -1)
            return jax.lax.scan(minibatch, carry, indices)

        (actor, value), metrics = jax.lax.scan(
            epoch, (actor, value), jax.random.split(key, cfg.ppo_epochs)
        )
        ploss, vloss, grad, value_grad, kl, entropy, _, _ = metrics.mean((0, 1))
        return (
            actor,
            value,
            {
                "actor_loss": ploss,
                "value_loss": vloss,
                "actor_grad_norm": grad,
                "value_grad_norm": value_grad,
                "approx_kl": kl,
                "entropy": entropy,
                "actor_update_finite": jnp.all(metrics[..., 6] > 0),
                "value_update_finite": jnp.all(metrics[..., 7] > 0),
            },
        )
