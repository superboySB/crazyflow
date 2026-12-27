"""On-policy actor/critic updates. All control, motor and physics ticks are at 250 Hz."""

from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from . import policy
from .world import switch


class Rollout(NamedTuple):
    obs: jax.Array
    central: jax.Array
    latent: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    terminal: jax.Array


def gae(value, reward, terminal, bootstrap, gamma, lam):
    def backward(c, transition):
        last, adv = c
        x, r, t = transition
        continuation = gamma * (1.0 - t)
        delta = r + continuation * last - x
        adv = delta + continuation * lam * adv
        return (x, adv), adv

    _, a = jax.lax.scan(
        backward, (bootstrap, j.zeros_like(bootstrap)), (value, reward, terminal), reverse=True
    )
    return a


def distance(s):
    return j.linalg.norm(s.metrics["target_position"] - s.xpos[:, 1], axis=-1)


def critic_inputs(s):
    return j.concatenate(
        [
            s.obs,
            (s.metrics["max_thrust"] - 0.125) * 30.0,
            (s.metrics["filtered_rpm_proxy"] - 0.30) * 10.0,
            s.metrics["motor_alpha"][:, None],
        ],
        -1,
    )


def shaped(old, new, u, r, done, objective):
    safe = j.clip(j.nan_to_num(r), -8.0, 8.0)
    if objective == "paper":
        return safe * 0.05
    before = distance(old)
    d = distance(new)
    diff = before - d
    velocity = j.linalg.norm(new.qvel[:, :3], axis=-1)
    speed = velocity / (1.0 + velocity)
    motion = j.mean(j.square(u - j.mean(u, -1, keepdims=True)), axis=(1, 2))
    score = (
        0.2 * safe
        + 1.6 * j.exp(-4 * d)
        + 1.1 * j.exp(-12 * d)
        + 0.6 * j.exp(-1.2 * d)
        - 0.35 * speed
        - 0.6 * motion
        + 125 * j.clip(diff, -0.015, 0.015)
        - 18.0 * done
    )
    return 0.05 * j.nan_to_num(score, nan=-18.0, posinf=-18.0, neginf=-18.0)


def logprob(z, mu, std):
    # Same fixed standard deviation in the old/new likelihood ratio.
    return -0.5 * j.sum(j.square((z - mu) / std), axis=-1)


def build(w, c):
    n, h = c["envs"], c["horizon"]
    mode = c["mode"]
    count = c["chunks"] * n * h
    batch = count // c["minibatches"]
    optimizer = optax.chain(optax.clip_by_global_norm(0.7), optax.scale_by_adam(eps=1.0e-5))

    def init(key):
        a, b = jax.random.split(key)
        actor_dim = w.index.shape[-1] if mode == "plain" else 32
        actor = policy.init(a, (actor_dim, 64, 64, 64, 4), 0.02)
        critic_dim = 6 + 22 * w.n + 8 * w.n + 1
        critic = policy.init(b, (critic_dim, 128, 128, 128, 1), 1.0)
        return (actor, critic), optimizer.init((actor, critic))

    def rollout(params, s, key, initial, std):
        actor, critic = params

        def step(carry, k):
            s, tick = carry
            obs = w.observe(s)
            central = critic_inputs(s)
            value = policy.forward(critic, central)[..., 0]
            mu = policy.means(actor, obs, mode)
            latent = mu + std * jax.random.normal(k, mu.shape)
            u = policy.actuate(obs, latent, mode)
            nxt, r, done = w.advance(s, u)
            failed = done | (~j.isfinite(r)) | (~j.all(j.isfinite(nxt.obs), -1))
            timeout = nxt.metrics["time"] >= c["episode"] / 250.0 - 1.0e-5
            end = failed | timeout
            reward = shaped(s, nxt, u, r, failed, c["objective"])
            d = j.nan_to_num(distance(nxt), nan=5.0, posinf=5.0)
            metrics = j.array(
                [
                    j.mean(j.minimum(d, 5.0)),
                    j.mean(failed),
                    j.mean(d < 0.2),
                    j.mean(j.clip(j.nan_to_num(r), -8.0, 8.0)),
                    j.mean(j.abs(u)),
                ]
            )
            row = Rollout(obs, central, latent, logprob(latent, mu, std), value, reward, end)
            reset = jax.tree.map(lambda x: j.roll(x, tick, axis=0), initial)
            return (switch(end, reset, nxt), tick + 1), (row, metrics)

        (s, _), (rows, metrics) = jax.lax.scan(step, (s, j.array(0)), jax.random.split(key, h))
        bootstrap = policy.forward(critic, critic_inputs(s))[..., 0]
        adv = gae(rows.value, rows.reward, rows.terminal, bootstrap, c["gamma"], c["gae"])
        return s, (rows, adv), metrics.mean(0)

    def optimize(params, rows, adv, target, std):
        actor, critic = params
        mu = policy.means(actor, rows.obs, mode)
        v = policy.forward(critic, rows.central)[..., 0]
        ratio = j.exp(j.clip(logprob(rows.latent, mu, std) - rows.log_prob, -10.0, 10.0))
        vloss = 0.5 * j.mean(j.square(v - target))
        clipped = j.clip(ratio, 1.0 - c["clip"], 1.0 + c["clip"])
        surrogate = -j.mean(j.minimum(adv[:, None] * ratio, adv[:, None] * clipped))
        kl = j.mean(ratio - 1.0 - j.log(ratio))
        info = j.array([surrogate, vloss, kl, j.mean(j.abs(ratio - 1.0) > c["clip"])])
        return surrogate + 0.5 * vloss, info

    def iteration(params, opt, s, key, initial, progress):
        k1, k2 = jax.random.split(key)
        rate = c["lr"] * (1.0 - 0.9 * progress)
        std = c["sigma"] * (1.0 - 0.68 * progress)

        def collect(s, key):
            s, b, m = rollout(params, s, key, initial, std)
            return s, (b, m)

        s, (data, m) = jax.lax.scan(collect, s, jax.random.split(k1, c["chunks"]))
        rows, adv = jax.tree.map(lambda x: x.reshape((count,) + x.shape[3:]), data)
        target = adv + rows.value
        norm = (adv - adv.mean()) / (adv.std() + 1.0e-6)

        def epoch(state, key):
            shuffled = jax.random.permutation(key, count).reshape(-1, batch)

            def minibatch(state, index):
                params, opt = state
                inputs = jax.tree.map(lambda x: x[index], (rows, norm, target))
                (_, logs), grad = jax.value_and_grad(optimize, has_aux=True)(params, *inputs, std)
                updates, opt = optimizer.update(grad, opt)
                params = jax.tree.map(lambda x, d: x - rate * d, params, updates)
                return (params, opt), logs

            return jax.lax.scan(minibatch, state, shuffled)

        (params, opt), logs = jax.lax.scan(epoch, (params, opt), jax.random.split(k2, c["epochs"]))
        return params, opt, s, j.concatenate([m.mean(0), logs.mean((0, 1)), j.array([rate, std])])

    return init, jax.jit(iteration)


def validation(w, c):
    @jax.jit
    def run(actor, s):
        def step(carry, _):
            s, alive = carry
            u = policy.act(actor, w.observe(s), c["mode"])
            nxt, r, done = w.advance(s, u)
            alive = alive & (~done) & j.isfinite(r) & j.all(j.isfinite(nxt.obs), -1)
            d = j.where(alive, j.minimum(distance(nxt), 3.0), 3.0)
            return (nxt, alive), d

        (s, alive), d = jax.lax.scan(
            step, (s, j.ones(s.obs.shape[0], bool)), None, length=c["duration"]
        )
        late = d[-250:].mean(0)
        hit = alive & (late < 0.2)
        quality = j.mean(2.0 * hit + 1.0 * alive + j.exp(-4.0 * late) - 0.5 * d.mean(0))
        return j.array([quality, j.mean(hit), j.mean(alive), j.mean(late), j.mean(d)])

    return run
