"""Small JAX adaptations of the INTACT and SADL losses in CleanJepa 702caae.

See CleanJepa-LICENSE. A three-frame (current, next, goal) sample supplies one
transition and two intents. The intent head is training-only for this task.
"""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular


def sigreg(z, directions):
    """Unit directions, symmetric trapezoidal integration, per-time batch statistics."""
    proj = z @ (directions / jnp.linalg.norm(directions, axis=0))
    t = jnp.linspace(0.0, 3.0, 17)
    phi = jnp.exp(-t * t / 2)
    weights = phi.at[1:-1].multiply(2.0) * (3.0 / 16.0)
    phase = proj[..., None] * t
    error = (jnp.cos(phase).mean(0) - phi) ** 2 + jnp.sin(phase).mean(0) ** 2
    return (error @ weights).mean() * len(z), ((1 - phi) ** 2 @ weights) * len(z)


def capacity(gram):
    size = gram.shape[0]
    chol = jnp.linalg.cholesky(jnp.eye(size) + 9.0 * gram)
    return jnp.clip(2 * jnp.log(jnp.diag(chol)).mean() / jnp.log(10.0), 0.0, 1.0)


def sadl(h, z, loss, collapsed):
    """Demand is detached, and the bridge sends gradients to h only."""
    h = h.reshape((-1, h.shape[-1]))
    z = jax.lax.stop_gradient(z).reshape((-1, z.shape[-1]))
    x = h - h.mean(0)
    y = z - z.mean(0)
    cx, cy = x.T @ x / len(x), y.T @ y / len(y)

    def factor(c):
        ridge = 0.001 * jnp.maximum(jnp.diag(c).mean(), 1e-6)
        return jnp.linalg.cholesky(c + ridge * jnp.eye(len(c)))

    corr = solve_triangular(factor(cx), x.T @ y / len(x), lower=True)
    corr = solve_triangular(factor(cy), corr.T, lower=True)
    # Here projection width <= encoder width.
    channel = capacity(corr @ corr.T)
    supply = jnp.minimum(capacity(cx / jnp.maximum(1e-6, (h * h).mean())), channel)
    attainable = capacity(cy / jnp.maximum(1e-6, (z * z).mean()))
    demand = jax.lax.stop_gradient(jnp.sqrt(attainable * jnp.clip(1 - loss / collapsed, 0.0, 1.0)))
    return jax.nn.relu(jnp.log(demand + 1e-6) - jnp.log(supply + 1e-6)) ** 2


def intents(z):
    current, nxt, goal = z[:, 0], z[:, 1], z[:, 2]
    return jnp.stack([nxt - current, jax.lax.stop_gradient(goal) - current], 1)


def nll(params, actions):
    mean, logstd = jnp.split(params, 2, -1)
    logstd = jnp.clip(logstd, -5.0, 2.0)
    return 0.5 * (((actions - mean) ** 2 * jnp.exp(-2 * logstd)) + 2 * logstd).mean(-1)


def auxiliary(w, h, actions, previous, key, mode):
    def dense(name, x):
        return x @ w[name]["kernel"] + w[name]["bias"]

    z = dense("project", h)
    reg, collapsed = sigreg(z, jax.random.normal(key, (16, 32)))
    action = jax.nn.silu(dense("action", actions))
    pred = dense("next", jax.nn.elu(dense("forward", jnp.concatenate([z[:, 0], action], -1))))
    err = ((pred - z[:, 1]) ** 2).mean()
    loss = err + 0.015 * reg
    m = intents(z)
    repeated = jnp.broadcast_to(z[:, 0:1], m.shape)
    prev = jnp.broadcast_to(jax.nn.silu(dense("action", previous))[:, None], m.shape)
    vector = jnp.concatenate([repeated, m, repeated * m, prev], -1)
    distribution = dense("dist", jax.nn.gelu(dense("inverse", vector)))
    local, goal = nll(distribution, actions[:, None]).mean(0)
    loss += jnp.where(mode >= 6, 0.1 * local + 0.05 * goal, 0.0)
    bridge = sadl(h, z, reg, collapsed)
    loss += jnp.where(mode == 7, 0.01 * bridge, 0.0)
    return loss, (err, reg, local, goal, bridge)
