"""Policy gradients for the same turn-based cooperative possession."""

import jax
import jax.numpy as j
import optax

from .. import policy
from . import arena


def network(key, sizes, gain=0.05):
    result = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        scale = (gain if i == len(sizes) - 2 else 1.0) / a**0.5
        result.append((jax.random.normal(jax.random.fold_in(key, i), (a, b)) * scale, j.zeros(b)))
    return result


def actor(key):
    return network(key, (arena.OBS, 64, 64, 2))


def optimizer(lr, length):
    rate = optax.cosine_decay_schedule(lr, length, alpha=0.06)
    return optax.chain(optax.clip_by_global_norm(0.5), optax.adam(rate, eps=1e-5))


def exploration(step, steps):
    return 0.07 + 0.36 * (1 - step / steps)


def team_return(seg):
    return arena.score(seg).sum(0) / 4.5


def gae(team, valid, values):
    """The whole team gets one end-of-possession reward. No individual rewards."""
    # Last observed decision receives the total, including a failed shot if one occurred.
    next_valid = j.concatenate((valid[1:], j.zeros_like(valid[:1])))
    r = (valid & ~next_valid) * team[None]
    next_v = j.concatenate((values[1:], j.zeros_like(values[:1])))
    td = r + next_valid * next_v - values

    def backward(carry, data):
        delta, mask = data
        g = mask * (delta + 0.97 * carry)
        return g, g

    adv = jax.lax.scan(backward, j.zeros_like(team), (td, valid), reverse=True)[1]
    return adv, adv + values


def logp(raw, mean, sigma):
    # Tanh Jacobian and normalization cancel in a ratio evaluated at the same sample.
    return -0.5 * j.sum(((raw - mean) / sigma) ** 2, axis=-1)


def make_ppo(steps, lr, epochs):
    actor_opt = optimizer(lr, steps * epochs)
    value_opt = optimizer(0.002, steps * epochs)

    def create(params, key):
        critic = network(key, (arena.OBS + 43, 96, 96, 1), gain=0.3)
        return (params, critic), (actor_opt.init(params), value_opt.init(critic))

    def update(weights, opts, seg, sigma):
        obs = jax.vmap(arena.observe)(seg.source, seg.stage)
        center = jax.vmap(arena.central)(seg.source, seg.stage)
        # Earlier components of the common score are available to the critic only.
        terms = arena.score(seg) / 4.5
        progress = j.cumsum(terms, 0) - terms
        center = arena.cat(center, progress[..., None])
        team = terms.sum(0)
        old_logp = logp(seg.pre_tanh, policy.mlp(weights[0], obs), sigma)
        values = policy.mlp(weights[1], center)[..., 0]
        adv, target = gae(team, seg.valid, values)

        def mean(x):
            return (x * seg.valid).sum() / j.maximum(1, seg.valid.sum())

        centered = adv - mean(adv)
        adv = jax.lax.stop_gradient(centered / j.sqrt(mean(centered**2) + 1e-6))

        def loss(w):
            new = logp(seg.pre_tanh, policy.mlp(w[0], obs), sigma)
            ratio = j.exp(j.clip(new - old_logp, -15, 15))
            pg = -mean(j.minimum(adv * ratio, adv * j.clip(ratio, 0.8, 1.2)))
            pred = policy.mlp(w[1], center)[..., 0]
            vf = 0.5 * mean((target - pred) ** 2)
            return pg + vf, (vf, mean((ratio - 1) - (new - old_logp)), mean(j.abs(ratio - 1) > 0.2))

        def epoch(carry, _):
            w, opt = carry
            (_, stats), grad = jax.value_and_grad(loss, has_aux=True)(w)
            dw, a = actor_opt.update(grad[0], opt[0])
            dv, b = value_opt.update(grad[1], opt[1])
            return (optax.apply_updates(w, (dw, dv)), (a, b)), stats

        (w, opt), (vf, kl, clip) = jax.lax.scan(epoch, (weights, opts), None, length=epochs)
        return (
            w,
            opt,
            dict(value_loss=vf.mean(), kl=kl.mean(), clip=clip.mean(), reward=team.mean()),
        )

    return create, update
