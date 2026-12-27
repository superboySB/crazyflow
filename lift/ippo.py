"""Adapt CrazyMARL IPPO to the same vector-state cache and checkpoint protocol.

Objective and architecture from IMRCLab/CrazyMARL baselines/IPPO/ippo_ff_mabrax.py.
See docs/CRAZYMARL-LICENSE (Apache 2.0). Pure JAX, no exporter or W&B hooks.
"""

import jax
import jax.numpy as j
import optax

from . import policy
from .learner import distance, gae
from .world import switch


def network(key, widths, zero_output):
    result = []
    for k, n, m in zip(
        jax.random.split(key, len(widths) - 1), widths[:-1], widths[1:], strict=True
    ):
        weight = jax.nn.initializers.glorot_uniform()(k, (n, m))
        result.append((weight, j.zeros(m)))
    if zero_output:
        result[-1] = jax.tree.map(j.zeros_like, result[-1])
    return tuple(result)


def likelihood(action, mu, log_std):
    return -0.5 * j.sum(
        j.square((action - mu) * j.exp(-log_std)) + 2.0 * log_std + j.log(2 * j.pi), axis=-1
    )


def build(w, c):
    n = c["envs"]
    count = n * c["horizon"] * w.n
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(c["lr"], eps=1.0e-5))

    def init(key):
        ka, kc = jax.random.split(key)
        d = w.index.shape[-1]
        nets = (
            network(ka, (d, 64, 64, 64, 4), True),
            network(kc, (d, 128, 128, 128, 1), False),
            j.zeros(4),
        )
        return nets, opt.init(nets)

    def objective(nets, examples):
        obs, action, log, v, adv = examples
        actor, critic, log_std = nets
        mu = policy.forward(actor, obs)
        value = policy.forward(critic, obs)[:, 0]
        clip = c["clip"]
        target = v + adv
        bounded = v + j.clip(value - v, -clip, clip)
        vf = 0.5 * j.mean(j.maximum(j.square(value - target), j.square(bounded - target)))
        ratio = j.exp(j.clip(likelihood(action, mu, log_std) - log, -20.0, 20.0))
        a = (adv - adv.mean()) / (adv.std() + 1.0e-8)
        surrogate = -j.mean(j.minimum(ratio * a, j.clip(ratio, 1.0 - clip, 1.0 + clip) * a))
        entropy = j.sum(log_std + 0.5 * j.log(2.0 * j.pi * j.e))
        loss = surrogate + 0.5 * vf - 0.01 * entropy
        kl = j.mean(ratio - 1.0 - j.log(ratio))
        return loss, j.array([surrogate, vf, kl, j.mean(j.abs(ratio - 1.0) > clip)])

    @jax.jit
    def iteration(nets, os, s, key, initial, progress):
        del progress
        actor, critic, log_std = nets
        k1, k2 = jax.random.split(key)

        def step(carry, k):
            s, tick = carry
            obs = w.observe(s)
            mu = policy.forward(actor, obs)
            v = policy.forward(critic, obs)[..., 0]
            # Preserve the raw action as in IPPO. MultiQuadEnv clips thrust internally.
            action = mu + j.exp(log_std) * jax.random.normal(k, mu.shape)
            log = likelihood(action, mu, log_std)
            nxt, r, done = w.advance(s, action)
            failed = done | (~j.isfinite(r)) | (~j.all(j.isfinite(nxt.obs), -1))
            end = failed | (nxt.metrics["time"] >= c["episode"] / 250.0 - 1.0e-5)
            d = j.nan_to_num(distance(nxt), nan=5.0, posinf=5.0)
            r = j.where(j.isfinite(r), r, -20.0)
            metrics = j.array(
                [
                    j.mean(j.minimum(d, 5.0)),
                    j.mean(failed),
                    j.mean(d < 0.2),
                    j.mean(r),
                    j.mean(j.abs(action)),
                ]
            )
            reset = jax.tree.map(lambda x: j.roll(x, tick, axis=0), initial)
            return (switch(end, reset, nxt), tick + 1), ((obs, action, log, v, r, end), metrics)

        (s, _), (rows, metrics) = jax.lax.scan(
            step, (s, j.array(0)), jax.random.split(k1, c["horizon"])
        )
        obs, action, log, v, r, done = rows
        last = policy.forward(critic, w.observe(s))[..., 0]
        adv = gae(v, r[..., None], done[..., None], last, c["gamma"], c["gae"])
        batch = jax.tree.map(
            lambda x: x.reshape((count,) + x.shape[3:]), (obs, action, log, v, adv)
        )

        def epoch(state, key):
            shuffled = jax.random.permutation(key, count).reshape(c["minibatches"], -1)

            def update(state, idx):
                nets, os = state
                inputs = jax.tree.map(lambda x: x[idx], batch)
                (_, logs), grads = jax.value_and_grad(objective, has_aux=True)(nets, inputs)
                delta, os = opt.update(grads, os)
                return (optax.apply_updates(nets, delta), os), logs

            return jax.lax.scan(update, state, shuffled)

        (nets, os), logs = jax.lax.scan(epoch, (nets, os), jax.random.split(k2, c["epochs"]))
        extra = j.array([c["lr"], j.exp(nets[-1]).mean()])
        return nets, os, s, j.concatenate([metrics.mean(0), logs.mean((0, 1)), extra])

    return init, iteration
