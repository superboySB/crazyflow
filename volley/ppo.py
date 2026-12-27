"""Shared PPO utilities for 25 Hz control and event-driven shot selection."""

from typing import NamedTuple

import jax
import jax.numpy as j
import numpy as np
import optax


class Batch(NamedTuple):
    observation: jax.Array
    state: jax.Array
    pre: jax.Array
    old: jax.Array
    valid: jax.Array
    reward: jax.Array


def init(key, width, outputs, hidden=64, gain=0.1):
    sizes = (width, hidden, hidden, outputs)
    return [
        (
            jax.random.normal(jax.random.fold_in(key, i), (a, b))
            * ((gain if i == 2 else 1.0) / a**0.5),
            j.zeros(b),
        )
        for i, (a, b) in enumerate(zip(sizes, sizes[1:]))
    ]


def save(path, params):
    np.savez(
        path,
        **{
            f"{k}{i}": np.asarray(a)
            for i, layer in enumerate(params)
            for k, a in zip(("w", "b"), layer)
        },
    )


def load(path):
    with np.load(path, allow_pickle=False) as d:
        return [(j.asarray(d[f"w{i}"]), j.asarray(d[f"b{i}"])) for i in range(3)]


def mlp(params, obs):
    for w, b in params[:-1]:
        obs = j.tanh(obs @ w + b)
    w, b = params[-1]
    return obs @ w + b


def gae(reward, valid, values, lam):
    more = j.concatenate((valid[1:], j.zeros_like(valid[:1])))
    v = j.concatenate((values[1:], j.zeros_like(values[:1])))
    td = reward + more * v - values

    def back(g, t):
        active, d = t
        a = active * (d + lam * g)
        return a, a

    advantage = jax.lax.scan(back, j.zeros_like(values[0]), (valid, td), reverse=True)[1]
    return advantage, advantage + values


def tx(rate, steps):
    return optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(optax.cosine_decay_schedule(rate, steps, alpha=0.05), eps=1e-5),
    )


def learner(steps, epochs, lr, lam=0.95, mini=1):
    actor = tx(lr, steps * epochs * mini)
    critic = tx(0.002, steps * epochs * mini)

    def start(a, c):
        return (a, c), (actor.init(a), critic.init(c))

    def update(weights, opts, batch, sigma, key):
        batch = jax.tree.map(jax.lax.stop_gradient, batch)
        val = mlp(weights[1], batch.state)[..., 0]
        advantage, target = gae(batch.reward, batch.valid, val, lam)

        def avg(mat):
            return j.sum(mat * batch.valid) / j.maximum(1, batch.valid.sum())

        advantage -= avg(advantage)
        advantage /= j.sqrt(avg(advantage**2) + 1e-7)
        data = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), (batch, advantage, target))
        count = data[0].valid.shape[0]
        if mini > 1:
            ids = jax.vmap(lambda k: jax.random.permutation(k, count))(
                jax.random.split(key, epochs)
            )
            ids = ids.reshape((epochs * mini, count // mini))
        else:
            ids = j.arange(epochs)

        def step(carry, index):
            w, opt = carry
            bt, adv, ret = jax.tree.map(lambda x: x[index], data) if mini > 1 else data

            def mean(t):
                return (bt.valid * t).sum() / j.maximum(1, bt.valid.sum())

            def loss(w):
                mu = mlp(w[0], bt.observation)
                log_ratio = 0.5 * j.sum(
                    ((bt.pre - bt.old) / sigma) ** 2 - ((bt.pre - mu) / sigma) ** 2, -1
                )
                ratio = j.exp(j.clip(log_ratio, -15, 15))
                pg = -mean(j.minimum(ratio * adv, j.clip(ratio, 0.8, 1.2) * adv))
                y = mlp(w[1], bt.state)[..., 0]
                vf = 0.5 * mean((ret - y) ** 2)
                return pg + vf, dict(
                    critic=vf,
                    kl=mean(ratio - 1 - log_ratio),
                    clip=mean(j.abs(ratio - 1) > 0.2),
                    policy=pg,
                )

            (_, stats), grad = jax.value_and_grad(loss, has_aux=True)(w)
            da, oa = actor.update(grad[0], opt[0])
            dc, oc = critic.update(grad[1], opt[1])
            return (optax.apply_updates(w, (da, dc)), (oa, oc)), stats

        (w, opts), info = jax.lax.scan(step, (weights, opts), ids)
        return w, opts, jax.tree.map(j.mean, info)

    return start, update
