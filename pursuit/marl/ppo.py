"""MAPPO with a shared decentralized actor and one centralized team value."""

import jax
import jax.numpy as jnp
import optax

from . import common as c
from . import real


def advantages(reward, value, lam):
    """Finite horizon, gamma=1, zero terminal value."""
    residual = reward + jnp.concatenate([value[1:], jnp.zeros_like(value[:1])]) - value

    def step(last, d):
        a = d + lam * last
        return a, a

    return jax.lax.scan(step, jnp.zeros_like(value[0]), residual, reverse=True)[1]


def objective(actor, obs, u, old_mean, advantage, clip):
    # Normal densities in pre-tanh coordinates: the identical bijection cancels.
    mean = c.apply(actor, obs)
    log_ratio = ((old_mean - u) ** 2 - (mean - u) ** 2).sum(-1) / (2 * c.STD**2)
    ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
    unclipped = ratio * advantage[:, None]
    clipped = jnp.clip(ratio, 1 - clip, 1 + clip) * advantage[:, None]
    return -jnp.minimum(clipped, unclipped).mean(), ((ratio - 1) - log_ratio).mean()


def build(cfg, low, tables, model=None):
    p = cfg["mappo"]
    epochs, batches = p["epochs"], p["minibatches"]
    count = c.H * cfg["batch"]

    def adam(lr):
        schedule = optax.cosine_decay_schedule(lr, cfg["updates"] * batches * epochs, alpha=0.1)
        return optax.chain(optax.clip_by_global_norm(0.5), optax.adam(schedule, eps=1e-5))

    policy_opt, value_opt = adam(p["lr"]), adam(p["value_lr"])

    def init(seed, actor):
        critic = c.network(jax.random.key(seed + 5000), [3 * c.OBS + 4, 128, 128, 1], 0.1)
        return actor, critic, policy_opt.init(actor), value_opt.init(critic)

    def value_loss(critic, x, target):
        return 0.5 * ((c.apply(critic, x)[..., 0] - target) ** 2).mean()

    def update(params, key):
        actor, critic, *_ = params
        a, b, d = jax.random.split(key, 3)
        scene = c.train_scene(a, cfg["batch"])
        noise = c.STD * jax.random.normal(b, (c.H, cfg["batch"], 3, 3))
        if model is None:
            obs, central, u, old_mean, reward = real.episode(
                low, tables, actor, scene, noise, "ppo"
            )
        else:
            from . import imagine

            x0 = imagine.initial(scene, tables)
            obs, central, u, old_mean, reward = imagine.rollout(
                actor, model, scene, x0, noise, cfg["mabptt"]["horizon"], ppo=True
            )

        value = c.apply(critic, central)[..., 0]
        adv = advantages(reward, value, p["gae_lambda"])
        target = adv + value
        norm_adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        flat = jax.tree.map(
            lambda v: v.reshape(count, *v.shape[2:]), (obs, central, u, old_mean, norm_adv, target)
        )
        shuffle = jax.vmap(lambda k: jax.random.permutation(k, count))
        index = shuffle(jax.random.split(d, epochs)).reshape(epochs * batches, -1)

        def minibatch(state, idx):
            actor, critic, pol_state, val_state = state
            obs, x, action, mean, adv, ret = (v[idx] for v in flat)
            (surrogate, kl), grad = jax.value_and_grad(objective, has_aux=True)(
                actor, obs, action, mean, adv, p["clip"]
            )
            loss, vg = jax.value_and_grad(value_loss)(critic, x, ret)
            change, pol_state = policy_opt.update(grad, pol_state)
            delta, val_state = value_opt.update(vg, val_state)
            state = (
                optax.apply_updates(actor, change),
                optax.apply_updates(critic, delta),
                pol_state,
                val_state,
            )
            return state, dict(
                policy_loss=surrogate, kl=kl, value_loss=loss, grad=optax.global_norm(grad)
            )

        params, stats = jax.lax.scan(minibatch, params, index)
        stats = jax.tree.map(jnp.mean, stats)
        return params, dict(**stats, reward=reward.mean())

    return init, jax.jit(update)
