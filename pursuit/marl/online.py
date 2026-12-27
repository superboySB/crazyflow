"""Compare online model BPTT with direct BPTT from the same true trajectory windows.

Both actors optimize an undiscounted ten-step team return with terminal state value.
Only the transition kernel differs. The value regression uses real episodes exclusively.
"""

import jax
import jax.numpy as jnp
import optax

from . import common as c
from . import imagine, real, world


def lambda_returns(reward, value, lam):
    """Gamma=1. V[T]=0 at the actual 8 s timeout, no termination on first capture."""

    def back(future, inputs):
        r, following = inputs
        target = r + (1 - lam) * following + lam * future
        return target, target

    last = jnp.zeros_like(value[:1])
    following = jnp.concatenate((value[1:], last))
    result = jax.lax.scan(back, last[0], (reward, following), reverse=True)[1]
    return jax.lax.stop_gradient(result)


def window(actor, critic, model, low, tables, scene, snapshot, index, perturb):
    """The bootstrap parameters are fixed, but gradients pass through the terminal state."""
    role = c.policy.roles(scene.agents)
    cyl = scene.cylinders
    physical = model is None
    start = real.restart(tables, scene, snapshot)
    if not physical:
        xi = real.domain(scene)
        data, prev, evader = start
        start = data.states.pos, real.state(data, prev), evader

    def features(state):
        if physical:
            data, _, evader = state
            pos, vel = data.states.pos, data.states.vel
        else:
            pos, x, evader = state
            vel = x[..., :3]
        obs, base = c.observation(role, pos, vel, evader, cyl)
        return obs, base, evader[0]

    def decision(state, eps):
        obs, base, _ = features(state)
        u = c.apply(actor, obs) + eps
        ref = c.reference(base, u)
        if physical:
            state, _ = real.advance(low, tables, state, ref, cyl, "direct")
            pos = state[0].states.pos
        else:
            pos, x, evader = state
            state = imagine.transition(model, xi, pos, x, evader, cyl, ref)
            pos = state[0]
        reward = c.team_reward(pos, state[2], cyl, u)
        return state, reward

    state, reward = jax.lax.scan(decision, start, perturb)
    obs, _, q = features(state)
    end = index + perturb.shape[0]
    terminal = c.apply(critic, real.central(obs, q, end))[..., 0]
    return reward, jnp.where(end == c.H, 0.0, terminal)


def select(path, starts, noise, h):
    """Gather a different contiguous window for each environment. Keep exploration paired."""
    env = jnp.arange(len(starts))
    times = jnp.arange(h)[:, None] + starts[None]
    state = jax.tree.map(lambda x: x[starts, env], path.start)
    return state, noise[times, env], path.reward[times, env]


def build(cfg, low, tables, physical):
    p = cfg["online"]
    batch, h = cfg["batch"], p["horizon"]
    total, warm = cfg["updates"], p["warmup"]
    schedule = optax.cosine_decay_schedule(p["lr"], total - warm, alpha=0.1)
    actor_opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(schedule, eps=1e-5))
    model_opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(p["model_lr"]))
    value_opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(p["value_lr"], eps=1e-5))

    def init(seed, net):
        critic = c.network(jax.random.key(seed + 5000), [3 * c.OBS + 4, 128, 128, 1], 0.1)
        model = mopt = None
        if not physical:
            model = c.network(jax.random.key(seed + 7000), [23, 128, 128, 128, 17], 0.5)
            mopt = model_opt.init(model)
        return net, actor_opt.init(net), critic, value_opt.init(critic), model, mopt, jnp.array(0)

    @jax.jit
    def update(params, key):
        net, ast, critic, vst, model, mst, it = params
        a, b, d = jax.random.split(key, 3)
        offset, fit = jax.random.split(d)
        scene = c.train_scene(a, batch)
        noise = c.STD * jax.random.normal(b, (c.H, batch, 3, 3))
        path = jax.tree.map(
            jax.lax.stop_gradient, real.episode(low, tables, net, scene, noise, "online")
        )
        stats = {"reward": path.reward.mean()}
        # Online identification from contiguous snippets of this batch only.
        if not physical:
            data = tuple(x.reshape(c.H, -1, x.shape[-1]) for x in path.model_data)
            data += (real.domain(scene).reshape(-1, 6),)

            def fit_model(carry, key):
                model, mst = carry
                loss, grad = jax.value_and_grad(world.error)(
                    model, data, key, p["fit_horizon"], cfg["model"]["batch"]
                )
                change, mst = model_opt.update(grad, mst)
                return (optax.apply_updates(model, change), mst), loss

            (model, mst), losses = jax.lax.scan(
                fit_model, (model, mst), jax.random.split(fit, p["model_fit_steps"])
            )
            stats["model/loss"] = losses.mean()

        targets = lambda_returns(path.reward, c.apply(critic, path.features)[..., 0], p["lambda"])

        def value_loss(weights):
            pred = c.apply(weights, path.features)[..., 0]
            return optax.huber_loss(pred, targets).mean()

        def fit_value(carry, _):
            critic, vst = carry
            error, grad = jax.value_and_grad(value_loss)(critic)
            change, vst = value_opt.update(grad, vst)
            return (optax.apply_updates(critic, change), vst), error

        (critic, vst), losses = jax.lax.scan(
            fit_value, (critic, vst), None, length=p["value_epochs"]
        )
        stats["critic/loss"] = losses.mean()
        starts = jax.random.randint(offset, (batch,), 0, c.H - h + 1)
        initial, eps, labels = select(path, starts, noise, h)

        def active(_):
            def objective(actor):
                reward, terminal = window(
                    actor, critic, model, low, tables, scene, initial, starts, eps
                )
                value = (reward.sum(0) + terminal).mean() / h
                return -value, (reward.mean(), terminal.mean(), jnp.mean(jnp.abs(reward - labels)))

            (loss, diagnostics), grad = jax.value_and_grad(objective, has_aux=True)(net)
            change, state = actor_opt.update(grad, ast)
            return (
                optax.apply_updates(net, change),
                state,
                (*diagnostics, loss, optax.global_norm(grad)),
            )

        def inactive(_):
            return net, ast, (jnp.array(0.0),) * 5

        net, ast, info = jax.lax.cond(it >= warm, active, inactive, None)
        stats.update(
            zip(
                ("window/reward", "window/bootstrap", "window/reward_mae", "actor/loss", "grad"),
                info,
            )
        )
        stats["actor/active"] = (it >= warm).astype(jnp.float32)
        return (net, ast, critic, vst, model, mst, it + 1), stats

    return init, update
