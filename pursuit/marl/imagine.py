"""MA-BPTT. The forward model alone advances drones during policy training."""

import jax
import jax.numpy as jnp
import optax

from pursuit import plant, policy, task

from . import common as c
from . import real, world


@jax.custom_jvp
def speed(force):
    return task.evader_velocity(force)


@speed.defjvp
def speed_jvp(primals, tangents):
    # The singleton target axis gives v_i=1.3 f_i/(abs(f_i)+eps). Bound the
    # derivative only: the upstream sign-like forward update is unchanged.
    (f,), (df,) = primals, tangents
    slope = 1.3 * task.EPS / (jnp.abs(f) + task.EPS) ** 2
    return speed(f), jnp.minimum(slope, 0.5) * df


def transition(model, xi, pos, x, evader, cyl, ref):
    # The single-agent MLP acts exclusively on the last axis, batching copies
    # for each world and each teammate. Interactions are computed below.
    y, dp = world.transition(model, x, ref, xi)

    def target_tick(evader, t):
        q, oc, memory = evader
        now = pos + dp * (t * 0.1)
        force = task.evader_force(now, q, cyl, oc)
        q = q + task.DT * speed(force)
        return c.observe_target(now + dp * 0.1, q, memory, cyl), None

    next_evader, _ = jax.lax.scan(target_tick, evader, jnp.arange(10))
    return pos + dp, y, next_evader


def rollout(net, model, scene, x0, noise, horizon, ppo=False, critic=None):
    role = policy.roles(scene.agents)
    xi = real.domain(scene)
    cyl = scene.cylinders
    start = (scene.agents, x0, c.reset(scene))

    def high(state, perturb):
        pos, x, evader = state
        obs, base = c.observation(role, pos, x[..., :3], evader, cyl)
        mean = c.apply(net, obs)
        u = mean + perturb
        ref = c.reference(base, u)
        state = transition(model, xi, pos, x, evader, cyl, ref)
        reward = c.team_reward(state[0], state[2], cyl, u)
        if ppo or critic is not None:
            return state, (obs, evader[0], u, mean, reward)
        return state, reward

    def window(state, noises):
        # Keep continuity of all 80 forward steps. Truncate the derivative
        # only between windows. No per-agent or teammate gradient is detached.
        detached = jax.tree.map(jax.lax.stop_gradient, state)
        return jax.lax.scan(jax.checkpoint(high), detached, noises)

    windows = noise.reshape(-1, horizon, *noise.shape[1:])
    if critic is not None:

        def bootstrapped(state, item):
            noises, end = item
            state, samples = window(state, noises)
            # V is probed before the next window detaches its initial state.
            pos, x, evader = state
            obs, _ = c.observation(role, pos, x[..., :3], evader, cyl)
            value = c.apply(critic, real.central(obs, evader[0], end))[..., 0]
            return state, (samples, jnp.where(end == c.H, 0.0, value))

        ends = jnp.arange(horizon, c.H + 1, horizon)
        _, (rewards, terminal) = jax.lax.scan(bootstrapped, start, (windows, ends))
    else:
        _, rewards = jax.lax.scan(window, start, windows)
    if ppo or critic is not None:
        obs, q, u, mean, reward = jax.tree.map(lambda v: v.reshape(c.H, *v.shape[2:]), rewards)
        t = jnp.broadcast_to(jnp.arange(c.H)[:, None, None] / c.H, (*reward.shape, 1))
        central = jnp.concatenate([obs.reshape(c.H, obs.shape[1], -1), q[:, :, 0], t], -1)
        if critic is not None:
            return reward, central, terminal
        return obs, central, u, mean, reward
    return rewards.reshape(c.H, -1)


def loss(net, model, scene, x0, noise, horizon):
    return -rollout(net, model, scene, x0, noise, horizon).mean()


def initial(scene, tables):
    zeros = jnp.zeros_like(scene.agents)
    data = plant.initialize(tables, scene.agents, zeros, *scene[3:])
    return real.state(data, zeros)


def build(cfg, model, tables):
    p = cfg["mabptt"]
    schedule = optax.cosine_decay_schedule(p["lr"], cfg["updates"], alpha=0.1)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(schedule, eps=1e-5))

    def init(seed, actor):
        return actor, opt.init(actor)

    @jax.jit
    def update(params, key):
        actor, state = params
        a, b, _ = jax.random.split(key, 3)
        scene = c.train_scene(a, cfg["batch"])
        noise = c.STD * jax.random.normal(b, (c.H, cfg["batch"], 3, 3))
        # Same exact reset as the simulator, never a physics step.
        x0 = initial(scene, tables)
        objective, grad = jax.value_and_grad(loss)(actor, model, scene, x0, noise, p["horizon"])
        delta, state = opt.update(grad, state)
        return (optax.apply_updates(actor, delta), state), dict(
            reward=-objective, grad=optax.global_norm(grad)
        )

    return init, update
