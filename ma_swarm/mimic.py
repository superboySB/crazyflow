"""Online SuperMimic-style updates and controls with a common frozen model."""

from typing import NamedTuple

import jax
import jax.numpy as j
import optax

from . import model, plant, task, train
from . import network as nn

GAMMA = task.GAMMA
LAMBDA = 0.95
VALUE_SCALE = 0.2
FIT = 4


class Path(NamedTuple):
    x: jax.Array
    u: jax.Array
    rewards: jax.Array
    features: jax.Array


def features(x, prev, scene, t):
    """The 115 privileged features used by MAPPO. Handles asynchronous offsets."""
    obs = task.observe(x, prev, scene)
    return task.centralized(obs, x, scene, j.asarray(t).reshape(-1, 1))


def collect(actor, scene, noise):
    """One true on-policy episode, without any gradients from the simulator."""
    d = plant.initial(scene.start, scene.wind)

    def tick(carry, inp):
        d, prev = carry
        e, t = inp
        x = plant.flight_state(d)
        obs = task.observe(x, prev, scene)
        u = task.action(nn.apply(actor, obs) + e, x, prev, scene)
        dn = plant.step(d, u)
        y = plant.flight_state(dn)
        reward = task.reward(x[..., :2], y[..., :2], u, prev, scene)
        return (dn, u), (y, u, reward, task.centralized(obs, x, scene, t))

    u0 = j.zeros_like(scene.start)
    _, (y, u, r, f) = jax.lax.scan(tick, (d, u0), (noise, j.arange(model.H)))
    x = j.concatenate((plant.flight_state(d)[None], y))
    return jax.tree.map(jax.lax.stop_gradient, Path(x, u, r, f))


def transition(wm, x, u, wind):
    """A learned single-vehicle state increment. Translation enters analytically."""
    z = j.concatenate((x[..., 2:], u, wind), axis=-1)
    dx = nn.apply(wm, z, jax.nn.silu)
    drift = 0.2 * x[..., 2:4]
    return x + dx.at[..., :2].set(drift + 0.1 * dx[..., :2])


def fit_loss(wm, start, path, wind):
    batch = j.arange(len(start))
    time = start[None] + j.arange(FIT)[:, None]

    def tick(x, inputs):
        u, label = inputs
        y = transition(wm, x, u, wind)
        delta = y - label
        return y, j.mean(j.sum(30 * delta[..., :2] ** 2, -1) + j.sum(delta[..., 2:] ** 2, -1))

    inputs = path.u[time, batch], path.x[time + 1, batch]
    return jax.lax.scan(tick, path.x[start, batch], inputs)[1].mean()


def value(critic, f):
    return nn.apply(critic, f)[..., 0] / VALUE_SCALE


def bootstrap(critic, x, u, scene, t):
    v = value(critic, features(x, u, scene, t))
    return j.where(t >= model.H, 0.0, v)


def targets(critic, f, r, terminal):
    """Detached lambda returns. Here terminal is in task reward units."""
    values = j.concatenate((value(critic, f)[1:], terminal[None]))

    def backward(future, pair):
        ri, vi = pair
        z = ri + GAMMA * ((1 - LAMBDA) * vi + LAMBDA * future)
        return z, z

    result = jax.lax.scan(backward, terminal, (r, values), reverse=True)[1]
    return jax.lax.stop_gradient(VALUE_SCALE * result)


def imagine(pi, wm, critic, scene, path, start, noise, horizon):
    """Differentiate the reward and the terminal critic through each drone's actions."""
    b = j.arange(len(start))
    previous = j.concatenate((j.zeros_like(scene.start)[None], path.u[:-1]))
    initial = path.x[start, b], previous[start, b]
    ticks = start[None] + j.arange(horizon)[:, None]

    def tick(carry, t):
        x, prev = carry
        obs = task.observe(x, prev, scene)
        u = task.action(nn.apply(pi, obs) + noise[t, b], x, prev, scene)
        y = transition(wm, x, u, scene.wind)
        r = task.reward(x[..., :2], y[..., :2], u, prev, scene)
        return (y, u), (r, task.centralized(obs, x, scene, t[:, None]))

    (x, u), (reward, f) = jax.lax.scan(tick, initial, ticks)
    end = bootstrap(critic, x, u, scene, start + horizon)
    obj = j.sum(reward * GAMMA ** j.arange(horizon)[:, None], 0) + GAMMA**horizon * end
    return -obj.mean() / horizon, (reward, f, end)


def apply(tx, params, state, grad):
    update, state = tx.update(grad, state, params)
    return optax.apply_updates(params, update), state


def experiment(actor_opt, warmup, horizon, nfit):
    wm_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.001))
    v_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.001))

    def init(key):
        pi = train.make_net(key)
        wm = nn.init(jax.random.fold_in(key, 24), (14, 64, 64, 12), scale=0.02)
        v = nn.init(jax.random.fold_in(key, 56), (115, 64, 64, 1))
        return pi, actor_opt.init(pi), wm, wm_opt.init(wm), v, v_opt.init(v)

    def update(state, scene, noise, key, i):
        pi, popt, wm, wopt, critic, copt = state
        path = collect(pi, scene, noise)
        n = len(scene.start)
        fit_key, start_key = jax.random.split(key)

        def step(carry, offsets):
            wm, wopt = carry
            err, g = jax.value_and_grad(fit_loss)(wm, offsets, path, scene.wind)
            return apply(wm_opt, wm, wopt, g), err

        offsets = jax.random.randint(fit_key, (nfit, n), 0, model.H - FIT + 1)
        (wm, wopt), err = jax.lax.scan(step, (wm, wopt), offsets)
        t0 = jax.random.randint(start_key, (n,), 0, model.H - horizon + 1)
        (_, (r, f, end)), g = jax.value_and_grad(imagine, has_aux=True)(
            pi, wm, critic, scene, path, t0, noise, horizon
        )
        learn = i > warmup
        pi, popt = jax.lax.cond(learn, lambda: apply(actor_opt, pi, popt, g), lambda: (pi, popt))
        real = targets(critic, path.features, path.rewards, j.zeros_like(end))
        imagined = targets(critic, f, r, end)

        def cost(c):
            a = optax.huber_loss(nn.apply(c, path.features)[..., 0], real).mean()
            b = optax.huber_loss(nn.apply(c, f)[..., 0], imagined).mean()
            return a + j.where(learn, b, 0.0)

        vl, vg = jax.value_and_grad(cost)(critic)
        critic, copt = apply(v_opt, critic, copt, vg)
        info = dict(
            train_return=path.rewards.sum(0).mean(),
            actor_grad_norm=optax.tree.norm(g),
            model_loss=err.mean(),
            critic_loss=vl,
            terminal_value=end.mean(),
            imagined_reward=r.mean(),
            actor_active=j.asarray(learn, dtype=j.float32),
        )
        return (pi, popt, wm, wopt, critic, copt), info

    return init, update


def cut(t, window, phase):
    return ((t + 1 + (0 if phase is None else phase)) % window == 0) & (t + 1 < model.H)


def chunks(pi, wm, critic, scene, noise, window, phase=None):
    """Same imagined actions, rewards and forward states for every horizon.

    Stop both the state and smoothed command only at a boundary. The end value
    still sees the last action through the current (not yet detached) state.
    """

    def decision(carry, pair):
        x, prev = carry
        e, t = pair
        obs = task.observe(x, prev, scene)
        u = task.action(nn.apply(pi, obs) + e, x, prev, scene)
        y = model.model_step(wm, x, u, scene.wind)
        r = task.reward(x[..., :2], y[..., :2], u, prev, scene)
        boundary = cut(t, window, phase)
        f = task.centralized(obs, x, scene, t)
        tail = j.zeros_like(r)
        if critic is not None:
            tail = j.where(boundary, bootstrap(critic, y, u, scene, t + 1), 0.0)
        if phase is None:
            nxt = jax.lax.cond(boundary, jax.lax.stop_gradient, lambda z: z, (y, u))
        else:
            nxt = jax.tree.map(
                lambda z: j.where(boundary[:, None, None], jax.lax.stop_gradient(z), z), (y, u)
            )
        return nxt, (r, f, tail)

    x0 = j.pad(scene.start, ((0, 0), (0, 0), (0, 10)))
    init = x0, j.zeros_like(scene.start)
    _, (r, f, tail) = jax.lax.scan(decision, init, (noise, j.arange(model.H)))
    discounts = GAMMA ** j.arange(model.H)[:, None]
    return -j.mean((r + GAMMA * tail) * discounts), (r, f, tail)


def frozen_experiment(actor_opt, window, with_value):
    """Short-window BPTT, with or without a learned end value, on one fixed model."""
    v_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.001))

    def init(key):
        pi = train.make_net(key)
        v = nn.init(jax.random.fold_in(key, 56), (115, 64, 64, 1)) if with_value else None
        return pi, actor_opt.init(pi), v, v_opt.init(v) if with_value else None

    def update(state, scene, noise, wm, phase=None):
        pi, popt, critic, copt = state
        (_, (r, f, tail)), grad = jax.value_and_grad(chunks, has_aux=True)(
            pi, wm, critic, scene, noise, window, phase
        )
        pi, popt = apply(actor_opt, pi, popt, grad)
        info = dict(train_return=r.sum(0).mean(), actor_grad_norm=optax.tree.norm(grad))
        if with_value:
            # Lambda returns use imagined transitions only. At a truncation,
            # reset the recursion to the estimate at the window's final state.
            values = j.concatenate((value(critic, f)[1:], j.zeros_like(r[:1])))

            def step(future, pair):
                t, reward, v, end = pair
                boundary = cut(t, window, phase)
                cont = j.where(boundary, end, (1 - LAMBDA) * v + LAMBDA * future)
                z = reward + GAMMA * cont
                return z, z

            _, z = jax.lax.scan(
                step, j.zeros_like(r[0]), (j.arange(model.H), r, values, tail), reverse=True
            )
            target = jax.lax.stop_gradient(VALUE_SCALE * z)

            def fit(carry, _):
                v, opt = carry

                def cost(params):
                    return j.mean((nn.apply(params, f)[..., 0] - target) ** 2)

                err, g = jax.value_and_grad(cost)(v)
                return apply(v_opt, v, opt, g), err

            (critic, copt), err = jax.lax.scan(fit, (critic, copt), None, length=4)
            info.update(critic_loss=err.mean(), terminal_value=tail.sum(0).mean())
        return (pi, popt, critic, copt), info

    return init, update
