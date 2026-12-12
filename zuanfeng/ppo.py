"""On-policy PPO on Gaussian residuals before tanh, with a learned baseline."""

import jax
import jax.numpy as jnp
import optax

from . import policy as net
from . import task
from .rollout import rollout
from .train import optimizer, update


def advantages(reward, value, gamma=0.985, lam=0.95):
    next_value = jnp.concatenate([value[1:], jnp.zeros_like(value[:1])])
    delta = reward + gamma * next_value - value

    def backward(carry, diff):
        out = diff + gamma * lam * carry
        return out, out

    return jax.lax.scan(backward, jnp.zeros_like(value[0]), delta, reverse=True)[1]


def make_ppo(args, actor, kind):
    epochs = 4
    minibatches = 8
    critic = net.init(jax.random.key(args.seed + 1), [actor[0][0].shape[0], 128, 128, 1])
    tx = optimizer(args.lr, args.steps * epochs * minibatches)
    vtx = optax.adam(0.001)

    def train(carry, key):
        policy, opt, value, vopt, iteration = carry
        scene_key, noise_key, shuffle_key = jax.random.split(key, 3)
        scene = task.sample(scene_key, args.batch)
        sigma = 0.04 + 0.09 * (1 - iteration / args.steps)
        eps = jax.random.normal(noise_key, (task.N, args.batch, 4))
        path = rollout(policy, scene, kind, noise=sigma * eps)
        reward = -jnp.log1p(path.cost * 4)
        v = net.mlp(value, path.obs)[..., 0]
        adv = advantages(reward, v)
        target = adv + v
        adv = (adv - adv.mean()) / jnp.maximum(adv.std(), 1.0e-5)
        data = (path.obs, path.raw, -0.5 * jnp.sum(eps * eps, -1), adv, target)
        count = task.N * args.batch
        flat = jax.tree.map(lambda x: x.reshape((count,) + x.shape[2:]), data)
        order = jax.vmap(lambda k: jax.random.permutation(k, count))(
            jax.random.split(shuffle_key, epochs)
        ).reshape((-1, count // minibatches))

        def body(c, indices):
            p, o, w, vo = c
            obs, raw, lp, a, ret = jax.tree.map(lambda x: x[indices], flat)

            def actor_loss(theta):
                z = (raw - net.mlp(theta, obs)) / sigma
                log_ratio = -0.5 * jnp.sum(z * z, -1) - lp
                ratio = jnp.exp(jnp.minimum(log_ratio, 10.0))
                return -jnp.minimum(ratio * a, jnp.clip(ratio, 0.8, 1.2) * a).mean()

            def critic_loss(theta):
                return ((net.mlp(theta, obs)[..., 0] - ret) ** 2).mean()

            al, g = jax.value_and_grad(actor_loss)(p)
            vl, vg = jax.value_and_grad(critic_loss)(w)
            return (*update(tx, p, o, g), *update(vtx, w, vo, vg)), (al, vl)

        result, (al, vl) = jax.lax.scan(body, (policy, opt, value, vopt), order)
        return (*result, iteration + 1), jnp.array([al.mean(), vl.mean(), reward.mean()])

    return (actor, tx.init(actor), critic, vtx.init(critic), jnp.array(0)), train
