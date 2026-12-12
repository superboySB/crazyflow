"""Online SuperTrack and SuperMimic adaptations for delayed attitude control.

The model has its own update on consecutive real windows. Its parameters are
fixed during the actor update. Only the actor is used in the real evaluation.
"""

import jax
import jax.numpy as jnp
import optax

from . import physics as ph
from . import policy as net
from . import task
from .ppo import advantages
from .rollout import rollout
from .train import optimizer, update

FIT = 4
HORIZON = 12
MODEL_UPDATES = 6
GAMMA = 0.985


def model_step(model, x, prev, u, d, increment):
    """Predict one policy interval in a local body frame."""
    R = ph.rotation(x)
    v, w, rpm = x[..., 7:10], x[..., 10:13], x[..., 13:17]
    body_v = (R.mT @ v[..., None])[..., 0]
    obs = jnp.concatenate(
        [
            R[..., 2, :],
            body_v,
            w * 0.4,
            (rpm - 16000) * 0.0005,
            (prev - ph.NEUTRAL) * 4,
            (u - ph.NEUTRAL) * 4,
            (d[..., :2] - 1) * 6,
            (R.mT @ d[..., 2:, None])[..., 0] * 2,
        ],
        -1,
    )
    pred = net.mlp(model, obs)
    dv = (R @ (pred[..., :3] * 0.12)[..., None])[..., 0]
    dw = pred[..., 3:6] * 1.2
    rpm_next = rpm + pred[..., 6:10] * 1000
    if increment:
        dp = (R @ (pred[..., 10:13] * 0.04)[..., None])[..., 0]
        rotvec = pred[..., 13:16] * 0.05
    else:
        # Decode interval-average accelerations with the six-tick symplectic rule.
        c = (ph.TICKS + 1) / (2 * ph.TICKS)
        dp = ph.DT * (v + c * dv)
        rotvec = ph.DT * (w + c * dw)
    return jnp.concatenate(
        [x[..., :3] + dp, ph.integrate(x[..., 3:7], rotvec), v + dv, w + dw, rpm_next], -1
    )


def fit_loss(model, inputs, increment):
    x0, prev, actions, domains, labels = inputs

    def body(x, item):
        last, u, d, target = item
        y = model_step(model, x, last, u, d, increment)
        scales = jnp.array([0.01] * 3 + [0.025] * 4 + [0.10] * 3 + [1.0] * 3 + [1000.0] * 4)
        return y, jnp.mean(((y - target) / scales) ** 2)

    return jax.lax.scan(body, x0, (prev, actions, domains, labels))[1].mean()


def make_world(args, actor):
    increment = args.method == "supermimic"
    batch = args.batch
    wm = net.init(jax.random.key(args.seed + 2), [26, 128, 128, 16 if increment else 10], 0.15)
    value = net.init(jax.random.key(args.seed + 1), [net.STATE_DIM, 128, 128, 1])
    tx = optimizer(args.lr, args.steps)
    wtx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(0.001))
    vtx = optax.adam(0.001)
    warmup = min(48, args.steps // 5)

    def train(carry, key):
        policy, opt, model, mopt, critic, vopt, it = carry
        k1, k2, k3, k4 = jax.random.split(key, 4)
        s = task.sample(k1, batch)
        noise = jax.random.normal(k2, (task.N, batch, 4)) * jnp.where(it < warmup, 0.22, 0.09)
        path = rollout(policy, s, noise=noise)
        domain = s.disturbances.mean(1)
        env = jnp.arange(batch)

        def fit(c, key):
            m, o = c
            start = jax.random.randint(key, (batch,), 0, task.N - FIT + 1)
            idx = start + jnp.arange(FIT)[:, None]
            examples = (
                path.state[start, env],
                path.prev[idx, env],
                path.action[idx, env],
                domain[idx, env],
                path.following[idx, env],
            )
            loss, g = jax.value_and_grad(fit_loss)(m, examples, increment)
            return update(wtx, m, o, g), loss

        (model, mopt), errors = jax.lax.scan(
            fit, (model, mopt), jax.random.split(k3, MODEL_UPDATES)
        )

        if increment:
            # Lambda returns from the physical trajectory, including the terminal tick.
            v = net.mlp(critic, path.obs)[..., 0]
            ret = v + advantages(-jnp.log1p(4 * path.cost), v, GAMMA)

            def value_loss(theta):
                return jnp.mean((net.mlp(theta, path.obs)[..., 0] - ret) ** 2)

            vl, grad = jax.value_and_grad(value_loss)(critic)
            critic, vopt = update(vtx, critic, vopt, grad)
        else:
            vl = jnp.array(0.0)
        start = jax.random.randint(k4, (batch,), 0, task.N - HORIZON + 1)

        def imagine(theta):
            def decision(x, prev, t):
                return net.observation(
                    x, prev, s.ref[t, env], s.ff[jnp.minimum(t, task.N - 1), env], s.roll, t
                )

            def body(c, t):
                x, prev = c
                obs, base = decision(x, prev, t)
                action = net.command(base, net.mlp(theta, obs))
                y = model_step(model, x, prev, action, domain[t, env], increment)
                cost = task.cost(y, s.ref[t + 1, env], s.roll, action, prev, t)
                return (y, action), cost

            init = (path.state[start, env], path.prev[start, env])
            (x, last), cost = jax.lax.scan(body, init, start + jnp.arange(HORIZON)[:, None])
            if increment:
                end = start + HORIZON
                obs, _ = decision(x, last, end)
                terminal = jnp.where(end == task.N, 0.0, net.mlp(critic, obs)[..., 0])
                returns = (-jnp.log1p(4 * cost) * GAMMA ** jnp.arange(HORIZON)[:, None]).sum(0)
                return -(returns + GAMMA**HORIZON * terminal).mean() / HORIZON
            return cost.mean()

        al, g = jax.value_and_grad(imagine)(policy)
        policy, opt = jax.lax.cond(
            it >= warmup, lambda _: update(tx, policy, opt, g), lambda _: (policy, opt), None
        )
        return (policy, opt, model, mopt, critic, vopt, it + 1), jnp.array([al, errors.mean(), vl])

    return (actor, tx.init(actor), wm, wtx.init(wm), value, vtx.init(value), jnp.array(0)), train
