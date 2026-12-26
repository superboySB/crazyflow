"""Joint swap, with a shared, goal-relative policy and one team reward."""

from typing import NamedTuple

import jax
import jax.numpy as j

from . import network as nn
from . import plant
from .model import MIX, H, model_step

N = 4
START = ((-2.4, -1.8), (-2.4, 1.8), (2.4, -1.8), (2.4, 1.8))
BOXES = ((-2.4, 0.0), (0.0, -1.8), (0.0, 0.0), (0.0, 1.8), (2.4, 0.0))
GOAL = 0.25
CLEAR = 0.12
SEPARATION = 0.48
WIDTH = 0.16
GAMMA = 0.99


class Scene(NamedTuple):
    start: jax.Array
    goals: jax.Array
    boxes: jax.Array
    wind: jax.Array


def scene(key, batch, suite="train"):
    s, g, b, w = jax.random.split(key, 4)

    def sample(k, n):
        return jax.random.uniform(k, (batch, n, 2), minval=-1.0, maxval=1.0)

    offset, gust = {
        "nominal": (0.0, 0.0),
        "train": (0.13, 0.22),
        "jitter": (0.18, 0.0),
        "wind": (0.18, 0.38),
        "stress": (0.25, 0.5),
    }[suite]
    a = j.asarray(START)
    return Scene(
        a + offset * sample(s, N),
        -a + offset * sample(g, N),
        j.asarray(BOXES) + offset * sample(b, 5),
        gust * sample(w, N),
    )


def norm(x):
    return j.sqrt(1e-8 + (x * x).sum(-1))


def axes(s):
    ex = s.goals - s.start
    ex = ex / norm(ex)[..., None]
    return j.stack([ex, j.stack([ex[..., 1], -ex[..., 0]], -1)], -1)


def observe(x, prev, s):
    p = x[..., :2]
    v = x[..., 2:4]
    rot = axes(s)

    def local(v):
        return j.einsum("...i,...ij->...j", v, rot)

    def obstacles(delta, mask):
        # Proximity and first moment of neighbours in front of each vehicle.
        rel = j.einsum("...ni,...ij->...nj", delta, rot)
        weight = j.exp(-j.sum((rel - j.array([0.55, 0])) ** 2, -1) * 1.4) * mask
        return j.concatenate([weight.sum(-1, keepdims=True), (weight[..., None] * rel).sum(-2)], -1)

    d = s.goals - p
    return j.concatenate(
        [
            local(d) * 0.25,
            local(v),
            local(prev),
            local(p) * 0.4,
            obstacles(p[:, None] - p[:, :, None], 1 - j.eye(N)),
            obstacles(s.boxes[:, None] - p[:, :, None], 1.0),
        ],
        -1,
    )


def action(z, x, prev, s):
    d = s.goals - x[..., :2]
    # Common untrained go-to-goal reference, no obstacle or teammate controller.
    base = d / j.sqrt(0.42**2 + j.sum(d * d, -1, keepdims=True))
    adj = j.einsum("...ij,...j->...i", axes(s), z)
    gate = 1 - j.exp(-4 * j.sum(d * d, -1, keepdims=True))
    target = 1.32 * j.tanh(base + gate * adj)
    return prev + MIX * (target - prev)


def reward(p, q, u, prev, s):
    before = norm(s.goals - p)
    after = norm(s.goals - q)
    pair = norm(q[:, None] - q[:, :, None]) + j.eye(N) * 20
    box = norm(q[:, :, None] - s.boxes[:, None])
    safety = 4.0 * j.exp(-((pair / 0.58) ** 2)).sum(-1) + 6.0 * j.exp(-((box / 0.43) ** 2)).sum(-1)
    border = 20 * j.sum(jax.nn.relu(j.abs(q) - 2.55) ** 2, -1)
    reach = j.exp(-((after / 0.35) ** 2))
    return (
        6 * (before - after)
        + 0.32 * reach
        - 0.09 * after
        - safety
        - border
        - 0.08 * j.sum((u - prev) ** 2, -1)
    ).mean(-1)


def margins(pos, s):
    p = pos[..., :2]
    pair = norm(p[..., None, :, :] - p[..., :, None, :]) + 20 * j.eye(N)
    box = norm(jax.nn.relu(j.abs(p[..., None, :] - s.boxes[..., None, :, :]) - WIDTH))
    return j.stack(
        [
            pair.min((-1, -2)) - SEPARATION,
            box.min((-1, -2)) - CLEAR,
            2.7 - j.abs(p).max((-1, -2)),
            0.3 - j.abs(pos[..., 2] - 1).max(-1),
        ],
        -1,
    )


def centralized(obs, x, s, t):
    # Whole team and known map. Discard the value function at test time.
    rows = j.concatenate([obs, x], -1)
    return j.concatenate(
        [
            rows.reshape(rows.shape[0], -1),
            s.boxes.reshape(rows.shape[0], -1),
            j.full((rows.shape[0], 1), t / H),
        ],
        -1,
    )


def imagine(net, model, s, noise, ppo=False):
    x = j.pad(s.start, ((0, 0), (0, 0), (0, 10)))

    def step(carry, pair):
        e, t = pair
        x, prev = carry
        obs = observe(x, prev, s)
        mean = nn.apply(net, obs)
        z = mean + e
        u = action(z, x, prev, s)
        y = model_step(model, x, u, s.wind)
        r = reward(x[..., :2], y[..., :2], u, prev, s)
        out = (obs, mean, z, centralized(obs, x, s, t), r) if ppo else r
        return (y, u), out

    _, r = jax.lax.scan(step, (x, j.zeros_like(s.start)), (noise, j.arange(H)))
    return r


def fly(net, s, noise, mode="train"):
    """Actions held 200 ms. Evaluation checks all 4,500 physical states."""
    d = plant.initial(s.start, s.wind)

    def step(carry, val):
        e, t = val
        d, prev = carry
        x = plant.flight_state(d)
        obs = observe(x, prev, s)
        mean = nn.apply(net, obs)
        z = mean + e
        u = action(z, x, prev, s)
        if mode == "train":
            dn = plant.step(d, u)
        else:

            def tick(d, _):
                d, _ = plant.tick(d, None)
                return d, d.states.pos

            def frame(d, _):
                d, pos = jax.lax.scan(tick, d, None, 10)
                return d, (pos, d.states.quat)

            staged = plant.state_control(d, plant.command(d, u))
            dn, (pos, quat) = jax.lax.scan(frame, staged, None, 10)
            margin = margins(pos, s).min(1)
        p = dn.states.pos[..., :2]
        r = reward(x[..., :2], p, u, prev, s)
        if mode == "train":
            out = (obs, mean, z, centralized(obs, x, s, t), r)
        elif mode == "record":
            out = (pos[:, -1], quat, margin, r)
        else:
            out = (p, margin.min(0), r)
        return (dn, u), out

    _, out = jax.lax.scan(step, (d, j.zeros_like(s.start)), (noise, j.arange(H)))
    return out


def evaluate(net, s):
    noise = j.zeros((H, *s.start.shape))
    p, clear, r = fly(net, s, noise, "eval")
    d = norm(p - s.goals)
    arrived = (d[-1] <= GOAL).all(-1)
    valid = (clear >= 0).all((0, 2))
    return dict(
        success=valid & arrived,
        safe=valid,
        reached=arrived,
        distance=d[-1].mean(-1),
        pair=(clear[:, :, 0] < 0).any(0),
        obstacle=(clear[:, :, 1] < 0).any(0),
        bounds=(clear[:, :, 2:] < 0).any((0, 2)),
        reward=r.sum(0),
        travel=norm(j.diff(j.concatenate([s.start[None], p]), axis=0)).sum(0).mean(-1),
    )
