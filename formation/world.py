"""Identify one 200 ms closed-loop Crazyflie transition, independent of team size."""

import json
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from . import control, plant, policy, task
from .log import Log

PERIOD = task.PER_ACTION * task.DT


class State(NamedTuple):
    """Single-vehicle state used by the learned model and team interactions."""

    pos: jax.Array
    vel: jax.Array
    quat: jax.Array
    ang_vel: jax.Array
    rotor_vel: jax.Array


def pack(states):
    """Encode motion relative to cruise, tilt, body rates and rotor velocities."""
    return jnp.concatenate(
        [
            states.vel - jnp.array([0.0, policy.CRUISE, 0.0]),
            states.quat[..., :3] * 5.0,
            states.ang_vel * 0.35,
            (states.rotor_vel - 15900.0) / 2200.0,
        ],
        axis=-1,
    )


def unpack(pos, x):
    """Reconstruct the near-hover state with a positive quaternion scalar."""
    tilt = x[..., 3:6] / 5
    w = jnp.sqrt(jnp.maximum(1e-6, 1.0 - jnp.sum(tilt**2, -1, keepdims=True)))
    return State(
        pos,
        x[..., :3] + jnp.array([0.0, policy.CRUISE, 0.0]),
        jnp.concatenate([tilt, w], axis=-1),
        x[..., 6:9] / 0.35,
        15900.0 + 2200 * x[..., 9:13],
    )


def domain(scene):
    """Return privileged plant parameters and wind for dynamics identification."""
    return jnp.concatenate([(scene.variation - 1) * 10, scene.wind * 3], -1)


def transition(model, pos, x, goal, xi):
    """Predict motion and the residual from trapezoidal displacement integration."""
    u = goal - jnp.stack([pos[..., 0], jnp.full_like(pos[..., 0], policy.CRUISE), pos[..., 2]], -1)
    z = jnp.concatenate([x, u, xi], -1)
    for w, b in model[:-1]:
        z = jax.nn.silu(z @ w + b)
    w, b = model[-1]
    out = z @ w + b
    y = out[..., :13]
    dp = (
        0.5 * PERIOD * (x[..., :3] + y[..., :3] + jnp.array([0.0, 2.0 * policy.CRUISE, 0.0]))
        + 0.025 * out[..., 13:]
    )
    return pos + dp, y


def collect(tables, shape, key, n):
    """Collect independent single-airframe examples from physical team flights."""
    a, b, d = jax.random.split(key, 3)
    scene = task.scenes(a, n, shape, 10, 2, 1.5)
    data = plant.initialize(
        tables, scene.initial, jnp.zeros_like(scene.initial), scene.rpy, scene.variation, scene.wind
    )
    sizes = (task.H, n, len(task.SHAPES[shape]))
    action = jax.random.randint(b, sizes, 0, policy.K)
    action = jnp.where(jax.random.uniform(d, sizes) > 0.45, 0, action)
    target = task.slots(shape)

    def step(data, action):
        before = data.states
        goal = policy.command(before.pos, target, action)

        def tick(data, _):
            return control.fly(data, goal, tables[0])[0], None

        data, _ = jax.lax.scan(tick, data, None, length=task.PER_ACTION)
        return data, (before.pos, pack(before), goal, data.states.pos, pack(data.states))

    _, labels = jax.lax.scan(step, data, action)
    return (
        *jax.tree.map(lambda x: x.reshape(task.H, -1, x.shape[-1]), labels),
        domain(scene).reshape(-1, 6),
    )


def simulate(model, pos, x, goals, xi):
    """Propagate open loop with a recorded sequence of absolute references."""

    def step(carry, goal):
        y = transition(model, *carry, goal, xi)
        return y, y

    return jax.lax.scan(step, (pos, x), goals)[1]


def loss(weights, data, key, window, n):
    """Regress random contiguous segments of the physical trajectories."""
    pos, x, goals, target_p, target_x, xi = data
    a, b = jax.random.split(key)
    ids = jax.random.randint(a, (n,), 0, x.shape[1])
    start = jax.random.randint(b, (n,), 0, task.H - window + 1)
    time_ids = start[None, :] + jnp.arange(window)[:, None]
    ps, ys = simulate(weights, pos[start, ids], x[start, ids], goals[time_ids, ids], xi[ids])
    p_loss = jnp.mean((ps - target_p[time_ids, ids]) ** 2)
    v_loss = jnp.mean((ys - target_x[time_ids, ids]) ** 2)
    return 250 * p_loss + v_loss


@jax.jit
def errors(weights, data):
    """Measure position and velocity RMSE at fixed prediction horizons."""
    pos, x, goals, true_p, true_x, xi = data
    ps, ys = simulate(weights, pos[0], x[0], goals, xi)

    def rmse(v):
        return jnp.sqrt(jnp.mean((v**2).sum(-1)))

    result = {}
    for t in (1, 5, 10, 25, 90):
        result[f"position_{t}"] = rmse(ps[t - 1] - true_p[t - 1])
        result[f"velocity_{t}"] = rmse(ys[t - 1, :, :3] - true_x[t - 1, :, :3])
    return result


def train(folder, tables, cfg):
    """Fit one shared vehicle model and select the smallest validation error."""
    wc = cfg["world"]
    seed = wc["seed"]
    key = jax.random.key(seed)
    log = Log(
        folder, dict(config=wc, tables=tables, seed=seed, device=jax.devices()[0].device_kind)
    )
    start = time.perf_counter()
    n = wc["validation"]
    if wc["worlds"] % n:
        raise ValueError("Use whole batches of validation size")
    batch = jax.jit(lambda k: collect(tables, cfg["shape"], k, n))
    valid, *segments = [
        jax.block_until_ready(batch(k)) for k in jax.random.split(key, 1 + wc["worlds"] // n)
    ]
    data = tuple(jnp.concatenate(v, axis=1 if i < 5 else 0) for i, v in enumerate(zip(*segments)))
    jax.block_until_ready(data)
    collect_s = time.perf_counter() - start
    print("collect_s", collect_s, flush=True)
    params = policy.init(jax.random.key(seed + 1), [22, 96, 96, 16], 0.5)
    schedule = optax.cosine_decay_schedule(wc["lr"], wc["updates"], alpha=0.04)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(schedule))
    state = opt.init(params)

    @jax.jit
    def step(params, state, key, data):
        error, grad = jax.value_and_grad(loss)(params, data, key, wc["horizon"], wc["batch"])
        change, state = opt.update(grad, state)
        return optax.apply_updates(params, change), state, error

    best = float("inf")
    for i in range(1, wc["updates"] + 1):
        params, state, err = step(params, state, jax.random.fold_in(key, 100 + i), data)
        if i == 1 or i % wc["validate_every"] == 0 or i == wc["updates"]:
            measurements = jax.device_get(errors(params, valid))
            score = float(measurements["position_5"])
            log.write(i, dict(loss=err, elapsed_s=time.perf_counter() - start, **measurements))
            if score < best:
                best = score
                log.checkpoint(params, i, best)
                (folder / "drift.json").write_text(
                    json.dumps(
                        dict(step=i, **{k: float(v) for k, v in measurements.items()}), indent=2
                    )
                    + "\n"
                )
    log.writer.close()
    timing = dict(
        total_s=time.perf_counter() - start,
        collect_s=collect_s,
        frames=(wc["worlds"] + n) * task.STEPS,
    )
    (folder / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
