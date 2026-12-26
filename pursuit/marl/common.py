"""Shared 10 Hz observations, bounded action, team objective and resets."""

import jax
import jax.numpy as jnp
import numpy as np

from pursuit import policy, task

H = 80
K = 5
OBS = 32
ACTION = 3
STD = 0.36


def network(key, dims, scale):
    result = []
    for i, (n, m) in enumerate(zip(dims, dims[1:])):
        gain = scale if i == len(dims) - 2 else 1.0
        result.append(
            (jax.random.normal(jax.random.fold_in(key, i), (n, m)) * gain / n**0.5, jnp.zeros(m))
        )
    return tuple(result)


def apply(params, x):
    for w, b in params[:-1]:
        x = jnp.tanh(x @ w + b)
    w, b = params[-1]
    return x @ w + b


def actor_init(seed):
    return network(jax.random.key(seed), [OBS, 32, 32, ACTION], 0.025)


def save(path, net, **metadata):
    np.savez(
        path, **metadata, **{f"p{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(net))}
    )


def read(path):
    with np.load(path, allow_pickle=False) as f:
        n = sum(k[1:].isdigit() and k.startswith("p") for k in f.files)
        return tuple((jnp.asarray(f[f"p{i}"]), jnp.asarray(f[f"p{i + 1}"])) for i in range(0, n, 2))


def train_scene(key, n):
    a, b = jax.random.split(key)
    base = task.scenes(a, n, 1.20)
    grid = task.random_cylinders(b, base)
    j = 3 * n // 4
    return jax.tree.map(lambda x, y: jnp.concatenate([x[:j], y[j:]]), base, grid)


def reset(scene):
    pos, q, cyl = scene[:3]
    oc = task.blocked(pos, q, cyl)
    xy = -0.72 * policy.unit(pos.mean(1, keepdims=True)[..., :2])
    estimate = jnp.concatenate([xy, 0.6 * jnp.ones_like(q[..., 2:])], -1)
    return q, oc, jnp.where(oc.all(1)[:, None, None], estimate, q)


def observation(role, pos, vel, evader, cyl):
    _, oc, memory = evader
    zero = jnp.zeros((pos.shape[0], policy.DIM))
    base = policy.guidance(zero, role, pos, vel, memory, cyl)
    # The two other agents are observed in cyclic order, without an ID channel.
    rel = jnp.concatenate((jnp.roll(pos, 1, axis=1) - pos, jnp.roll(pos, -1, axis=1) - pos), -1)
    relv = jnp.concatenate((jnp.roll(vel, 1, axis=1) - vel, jnp.roll(vel, -1, axis=1) - vel), -1)
    pillars = task.nearby(pos, cyl).reshape(*pos.shape[:2], 6)
    obs = jnp.concatenate(
        (pos, vel, memory - pos, role[..., None], (~oc)[..., None], rel, relv, pillars, base), -1
    )
    return obs, base


def reference(base, u):
    return base + jnp.tanh(u) * jnp.array([0.38, 0.38, 0.35])


def team_reward(pos, evader, cyl, u):
    """Shared smooth team reward at decision times. Hard scoring remains at 100 Hz."""
    q, oc, _ = evader
    dist = jnp.sqrt(jnp.sum((pos - q) ** 2, -1) + 1e-6)
    catch = 1 - jnp.prod(1 - (~oc) * jax.nn.sigmoid((0.30 - dist) / 0.045), 1)
    pair = jnp.sqrt(jnp.sum((pos - jnp.roll(pos, 1, axis=1)) ** 2, -1) + 1e-6)
    pillar = jnp.sqrt(jnp.sum((pos[:, :, None, :2] - cyl[:, None]) ** 2, -1) + 1e-6)
    radius = jnp.sqrt(jnp.sum(pos[..., :2] ** 2, -1) + 1e-6)
    penalty = jax.nn.sigmoid((0.16 - pair) / 0.015).sum(1)
    penalty += jax.nn.sigmoid((0.19 - pillar) / 0.015).sum((1, 2))
    penalty += jax.nn.sigmoid((radius - 0.87) / 0.015).sum(1)
    penalty += jax.nn.sigmoid((jnp.abs(pos[..., 2] - 0.60) - 0.54) / 0.02).sum(1)
    return (
        2 * catch - 0.35 * dist.mean(1) - 2.5 * penalty - 0.035 * jnp.mean(jnp.tanh(u) ** 2, (1, 2))
    )


def move_target(pos, evader, cyl):
    q, oc, _ = evader
    force = task.evader_force(pos, q, cyl, oc)
    return q + task.DT * task.evader_velocity(force)


def observe_target(pos, q, old, cyl):
    oc = task.blocked(pos, q, cyl)
    return q, oc, jnp.where(oc.all(1)[:, None, None], old, q)
