"""Closed-loop simulation, with no access to future physical observations."""

from typing import NamedTuple

import jax
import jax.numpy as j

from . import paths, plant, task


class Scene(NamedTuple):
    ref: jax.Array
    start: jax.Array
    factors: jax.Array
    bias: jax.Array
    amplitude: jax.Array
    phase: jax.Array
    delay: jax.Array


class State(NamedTuple):
    x: plant.Drone
    i: jax.Array
    history: jax.Array
    feedback: jax.Array


def scene(key, n, name="train", level=task.TRAIN):
    keys = jax.random.split(key, 8)
    t = task.DT * j.arange(task.LENGTH + 10 * task.STRIDE + 1)
    xy = task.sample(keys[0], n, t, name)
    train = name == "train"
    mass, drag, rpm, wind, z, delay = task.uncertainty(level, train)

    def u(k):
        return jax.random.uniform(keys[k], (n, 3), minval=-1.0, maxval=1.0)

    amp = j.array([wind, wind, z])
    return Scene(
        paths.references(xy),
        u(1) * task.attitude(level, train),
        1.0 + u(2) * j.array([mass, drag, rpm]),
        0.65 * amp * u(3),
        0.35 * amp * u(4),
        j.pi * u(5),
        jax.random.randint(keys[6], (n,), 0, delay + 1),
    )


def start(model, s, buffer=3):
    x = plant.initial(model[0], s.start)
    n = len(x.pos)
    return State(x, j.zeros(n, j.int32), j.zeros((n, buffer, 4)), j.zeros((n, 18)))


def preview(s, i):
    return s.ref[j.arange(len(i))[:, None], i[:, None] + task.STRIDE * j.arange(10), :3]


def normalize(z):
    return z / j.sqrt(1.0e-9 + j.sum(z * z, -1, keepdims=True))


def inputs(state, s, method, window=None):
    x, i, history, _ = state
    if window is None:
        window = preview(s, i)
    rel = window - x.pos[:, None]
    rot = plant.matrix(x)
    # Heading-relative channels preserve the yaw symmetry of the task.
    axis = normalize(rot[:, :2, 0])
    bx, by = axis[:, 0:1], axis[:, 1:2]
    heading = j.stack([j.concatenate([bx, by], 1), j.concatenate([-by, bx], 1)], 2)

    def local(u):
        return j.concatenate([j.einsum("b...i,bij->b...j", u[..., :2], heading), u[..., 2:]], -1)

    if method == "blind":
        rel = j.broadcast_to(rel[:, :1], rel.shape)
    gap = task.DT * task.STRIDE
    v = (rel[:, 2] - rel[:, 0]) / (2 * gap)
    vfar = (rel[:, 4] - rel[:, 2]) / (2 * gap)
    delta = v - x.vel
    acc_ff = j.clip((vfar - v) / (2 * gap), -9.0, 9.0)
    # A common preview feedback controller. No randomized parameter enters it.
    accel = 22 * rel[:, 0] + 6.5 * delta + 0.48 * x.vel + 0.52 * acc_ff
    accel = j.clip(accel, -10.0, 10.0).at[:, 2].add(9.81)
    desired = normalize(accel)
    body = j.einsum("bji,bj->bi", rot, desired)
    roll = -13.0 * body[:, 1] + 6.8 * rot[:, 2, 1]
    pitch = 13.0 * body[:, 0] - 6.8 * rot[:, 2, 0]
    total = j.clip(accel[:, 2] / j.maximum(0.68, rot[:, 2, 2]), 3.0, 17.0)
    base = j.stack((roll, pitch, task.offset(x, rot)[:, 0], total - 9.81), 1)
    policy = j.concatenate(
        [
            (local(rel) * 1.6).reshape(len(i), -1),
            local(x.vel) * 0.6,
            local(delta),
            local(acc_ff) * 0.17,
            rot[:, 2, :],
            rot.reshape(len(i), 9),
            task.features(window, x, rot, history[:, :3], state.feedback, method),
        ],
        1,
    )
    return j.clip(policy, -6.0, 6.0), base


def command(model, method, base, raw):
    if method in ("direct", "freegrad"):
        u = j.tanh(raw) * j.array([7.5, 7.5, 2.0, 7.0])
    else:
        amount = j.tanh(raw) * j.array([2.8, 2.8, 1.6, 4.0])
        u = base + amount
    scale = j.array([8.0, 8.0, 2.0, 7.0])
    act = j.clip(u / scale, -1.0, 1.0)
    return act


def transition(model, state, s, action, method="ppo"):
    x, i, hist, prev = state
    history = j.concatenate((action[:, None], hist[:, :-1]), 1)
    delayed = history[j.arange(len(i)), s.delay]
    cmd = delayed * j.array([8.0, 8.0, 2.0, 7.0])
    cmd = cmd.at[:, 3].set((cmd[:, 3] + 9.81) * model[0]["mass"])
    t = i[:, None] * task.DT
    wind = s.bias + s.amplitude * j.sin(s.phase + t * j.array([1.3, 2.1, 1.7]))
    y = plant.integrate(model, x, cmd, s.factors, wind, task.TICKS)
    index = i + 1
    ref = s.ref[j.arange(len(i)), index]
    delta = ref[:, :3] - y.pos
    dist = j.sqrt(1.0e-12 + j.sum(delta**2, 1))
    rot = plant.matrix(y)
    reward = task.score(y, ref, action, hist[:, 0], dist, index, rot)
    feedback = task.feedback(x, y, action, rot, prev, method)
    fail = task.failure(y, dist)
    return State(y, index, history, feedback), reward, dist, fail


def reset_if(done, initial, state):
    def pick(a, b):
        return j.where(done.reshape((len(done),) + (1,) * (a.ndim - 1)), a, b)

    return jax.tree.map(pick, initial, state)


def compensated(model, state, s, method, ticks):
    """Predict to actuation using a known common delay and the nominal vehicle."""

    def queued(k, x):
        # At time t, the queue contains commands t-D through t-1 in that order.
        sent = state.history[:, ticks - 1 - k]
        u = sent * j.array([8.0, 8.0, 2.0, 7.0])
        cmd = u.at[:, 3].set((u[:, 3] + 9.81) * model[0]["mass"])
        return plant.integrate(model, x, cmd, j.ones_like(x.vel), j.zeros_like(x.vel), task.TICKS)

    predicted = jax.lax.fori_loop(0, ticks, queued, state.x)
    # Interpolate only the ten existing points. Hold the last point past the horizon.
    points = preview(s, state.i)
    offsets = j.minimum(j.arange(10) + ticks / task.STRIDE, 9.0)
    lo = offsets.astype(j.int32)
    hi = j.minimum(lo + 1, 9)
    window = points[:, lo] + (points[:, hi] - points[:, lo]) * (offsets - lo)[:, None]
    return inputs(state._replace(x=predicted), s, method, window)
