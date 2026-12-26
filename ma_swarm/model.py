"""Fit a differentiable model of one CF21B including its closed-loop controller."""

import time
from functools import partial

import jax
import jax.numpy as j
import optax

from . import network as nn
from . import plant

H = 45
MIX = 0.38


def model_step(net, x, action, wind):
    # Translation equivariant. The learned output gives displacement and next internal state.
    z = j.concatenate([x[..., 2:], action, wind], -1)
    y = nn.apply(net, z, jax.nn.silu)
    return j.concatenate([x[..., :2] + 0.2 * y[..., :2], y[..., 2:]], -1)


def predict(net, start, actions, wind):
    def body(x, u):
        y = model_step(net, x, u, wind)
        return y, y

    return jax.lax.scan(body, start, actions)[1]


@partial(jax.jit, static_argnums=1)
def collect(key, n):
    # Each independent pilot holds a randomly sampled command for 1 to 16 ticks.
    kc, ks, kw = jax.random.split(key, 3)
    target = jax.random.uniform(kc, (H, n, 2), minval=-1.32, maxval=1.32)
    hold = jax.random.uniform(ks, (H, n, 1)) < j.linspace(0.06, 1, n)[None, :, None]
    wind = jax.random.uniform(kw, (n, 2), minval=-0.42, maxval=0.42)
    data = plant.initial(j.zeros((n, 1, 2)), wind[:, None])

    def body(carry, inputs):
        d, prev, u = carry
        a = j.where(inputs[1], inputs[0], prev)
        u = u + MIX * (a - u)
        d = plant.step(d, u[:, None])
        return (d, a, u), (plant.flight_state(d)[:, 0], u)

    _, (states, actions) = jax.lax.scan(body, (data, target[0], j.zeros_like(wind)), (target, hold))
    return j.concatenate([plant.flight_state(data)[:, 0][None], states]), actions, wind


def score(net, data):
    x, u, w = data
    pred = predict(net, x[0], u, w)
    err = j.sum((pred[..., :2] - x[1:, ..., :2]) ** 2, -1)
    return j.sqrt(err.mean(1)[j.array([0, 4, 14, H - 1])])


def loss(net, x, u, w):
    y = predict(net, x[0], u, w)
    err = y - x[1:]
    return j.mean(j.sum(err[..., :2] ** 2, -1) * 30 + j.sum(err[..., 2:] ** 2, -1))


def fit(out, steps=4000, n=4096, seed=591):
    t = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    log = nn.Logger(out)
    k1, k2, k3, k4 = jax.random.split(jax.random.key(seed), 4)
    train = collect(k1, n)
    val = collect(k2, n // 4)
    jax.block_until_ready((train, val))
    collected = time.perf_counter() - t
    net = nn.init(k3, (14, 64, 64, 12))
    opt = optax.chain(
        optax.clip_by_global_norm(2.0),
        optax.adam(optax.cosine_decay_schedule(0.003, steps, alpha=0.04)),
    )

    @jax.jit
    def update(carry, keys, data):
        x, u, w = data

        def part(carry, key):
            net, state = carry
            i, r = jax.random.split(key)
            idx = jax.random.randint(i, (512,), 0, n)
            start = jax.random.randint(r, (512,), 0, H - 8 + 1)
            inds = start[None] + j.arange(9)[:, None]
            cost, g = jax.value_and_grad(loss)(net, x[inds, idx], u[inds[:-1], idx], w[idx])
            diff, state = opt.update(g, state, net)
            return (optax.apply_updates(net, diff), state), cost

        return jax.lax.scan(part, carry, keys)

    assess = jax.jit(score)
    state = opt.init(net)
    history = []
    best = float("inf")
    for start in range(0, steps, 100):
        end = min(start + 100, steps)
        keys = jax.random.split(jax.random.fold_in(k4, start), end - start)
        (net, state), cost = update((net, state), keys, train)
        errs = assess(net, val).tolist()
        row = dict(
            step=end,
            loss=float(cost.mean()),
            **{f"rmse_{i}": e for i, e in zip([1, 5, 15, H], errs)},
        )
        log.log(end, **{k: v for k, v in row.items() if k != "step"})
        print("model", end, errs, flush=True)
        history.append(row)
        if sum(errs) < best:
            nn.save(net, out / "best.npz")
            best = sum(errs)
            chosen = row
    log.close()
    nn.report(
        out / "metrics.json",
        dict(
            seed=seed,
            steps=steps,
            n=n,
            collect_s=collected,
            total_s=time.perf_counter() - t,
            agent_steps=(n + n // 4) * H,
            best=chosen,
            history=history,
        ),
    )
