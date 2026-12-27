"""Batched continuous rallies with genuine rotor motion at 500 Hz and event-level RL."""

from typing import NamedTuple

import jax
import jax.numpy as j

from . import plant as cf
from . import policy as pi
from . import ppo, rules
from .contact import collide

OBS = 23
STATE = 29
MAX_DECISIONS = 32
LEVELS = {
    "nominal": (0.0, 0.0, 0.0, 0.0),
    "breeze": (0.025, 0.06, 0.16, 0.012),
    "gust": (0.06, 0.12, 0.55, 0.045),
}


class World(NamedTuple):
    domain: jax.Array
    restitution: jax.Array
    learner: jax.Array
    opponent: jax.Array


class State(NamedTuple):
    x: jax.Array
    ball: jax.Array
    velocity: jax.Array
    count: jax.Array
    gap: jax.Array
    cooldown: jax.Array
    pending: jax.Array
    goal: jax.Array
    remaining: jax.Array
    alive: jax.Array
    duration: jax.Array
    outcome: jax.Array
    code: jax.Array
    crosses: jax.Array
    highs: jax.Array
    target: jax.Array
    downward: jax.Array
    error: jax.Array
    spike: jax.Array
    pay: jax.Array


def reset(task, p, key, n, level, opponent):
    rand = jax.random.uniform(key, (n, 2, 14), minval=-1.0, maxval=1.0)
    origin = rules.ANCHORS[task]
    duel = task == "duel"
    pos = origin + rand[..., :3] * j.array([0.1, 0.1, 0.1] if duel else [0.5, 0.5, 0.2])
    rpy = rand[..., 3:6] * j.array([0.1, 0.1, 0.0] if duel else [0.1 * j.pi, 0.1 * j.pi, j.pi])
    if duel:
        rpy = rpy.at[:, 1, 2].set(j.pi)
    zero = j.zeros_like(pos)
    x = cf.initialize(p, pos, rpy, zero, zero)
    b = pos[:, 0] + j.array([0.0, 0.0, 1.5 if duel else 2.0])
    m, r, w, c = level
    variation = rand[..., 6:11] * j.array([m, r, w, w, 0.6 * w])
    domain = j.array([1.0, 1.0, 0.0, 0.0, 0.0]) + variation
    rest = pi.RESTITUTION + rand[:, 0, 11:12] * c
    side = j.arange(n) % 2 if duel else j.zeros(n, j.int32)
    modes = j.where(
        opponent == 3,
        j.where(rand[:, 1, 12] < -0.5, 0, j.where(rand[:, 1, 12] < 0.0, 1, 2)),
        opponent,
    )
    modes = j.where(opponent == 4, (j.arange(n) // 2) % 2, modes)
    context = World(domain, rest, side, modes)
    z = j.zeros(n, j.int32)
    init = State(
        x,
        b,
        j.zeros_like(b),
        z,
        z + 100,
        j.zeros((n, 2), j.int32),
        z == 0,
        j.zeros((n, 7)),
        j.zeros((n, 1)),
        z == 0,
        z,
        z,
        z,
        z,
        z,
        z > 0,
        z > 0,
        j.zeros(n),
        j.zeros(n),
        j.zeros((n, 2)),
    )
    return init, context


def at(a, i):
    return a[j.arange(i.shape[0]), i]


def intercept(ball, v, height):
    vz = v[:, 2:]
    t = (vz + j.sqrt(j.maximum(0.01, vz**2 + 19.62 * (ball[:, 2:] - height)))) / 9.81
    t = j.clip(t, 0.075, 2.1)
    return ball + v * t + 0.5 * pi.G * t**2, v + pi.G * t, t


def observe(task, state):
    idx = state.count % 2
    x = at(state.x, idx)
    other = at(state.x, 1 - idx)
    own = rules.ANCHORS[task][idx]
    opp = rules.ANCHORS[task][1 - idx]
    sign = j.where(idx == 1, -1.0, 1.0)
    if task == "attack":
        sign = j.ones_like(sign)
    signx = sign if task == "duel" else j.ones_like(sign)
    flip = j.stack((signx, sign, j.ones_like(sign)), -1)
    height = own[:, 2:] + 0.18
    drop = state.count[:, None] == 0
    height = j.where(drop, state.ball[:, 2:] - (1.11 if task == "duel" else 1.47), height)
    contact, incoming, t = intercept(state.ball, state.velocity, height)
    role = j.stack((idx == 0, idx == 1, state.count == 0), -1)
    obs = j.concatenate(
        (
            (x[:, :3] - own) * flip,
            x[:, 7:10] * flip / 2,
            cf.axes(x)[..., 2] * flip,
            (other[:, :3] - opp) * flip,
            (contact - own) * flip,
            incoming * flip / 7.0,
            t - 1.0,
            role,
            state.duration[:, None] / rules.HORIZON[task],
        ),
        -1,
    )
    center = j.concatenate((obs, other[:, 7:10] * flip / 2, cf.axes(other)[..., 2] * flip), -1)
    return obs, center, flip, height


def aim(task, p, s, raw, flip, height):
    """Learn time of flight, horizontal target, and interception height."""
    ctrl = j.tanh(raw)
    idx = s.count % 2
    drop = s.count[:, None] == 0
    dz = j.where(drop, 0.19, 0.30) * ctrl[:, 3:]
    b, v, t = intercept(s.ball, s.velocity, height + dz)
    target = rules.ANCHORS[task][1 - idx] + j.array([0.0, 0.0, 0.18])
    if task == "attack":
        spike = (idx == 1)[:, None]
        base = j.where(spike, j.array([-3.3, 0.0, 0.2]), target)
        amplitude = j.where(spike, j.array([2.5, 2.0]), j.array([1.3, 1.3]))
        target = base.at[:, :2].add(amplitude * ctrl[:, :2])
        flight = j.where(spike, 1.07 + 0.36 * ctrl[:, 2:3], 1.26 + 0.245 * ctrl[:, 2:3])
    elif task == "juggle":
        target = target.at[:, :2].add(0.9 * flip[:, :2] * ctrl[:, :2])
        flight = 1.16 + 0.33 * ctrl[:, 2:3]
    else:
        target = target.at[:, :2].add(flip[:, :2] * j.array([1.25, 1.82]) * ctrl[:, :2])
        flight = 0.935 + 0.315 * ctrl[:, 2:3]
    return pi.impact(p, b, v, target, flight), t


def decide(task, p, w, s, actor, opponent, noise, script, opening=None):
    valid = s.alive & s.pending
    obs, center, flip, height = observe(task, s)
    mean = ppo.mlp(actor, obs)
    if opening is not None:
        first = (s.count == 0)[:, None]
        mean = j.where(first, ppo.mlp(opening[0], obs), mean)
        noise = j.where(first, noise, 0.0)
    raw = mean + noise
    if task == "duel":
        opp = (s.count % 2) != w.learner
        baseline = j.where((w.opponent == 0)[:, None], j.zeros_like(script), script)
        raw = j.where(
            opp[:, None], j.where((w.opponent == 2)[:, None], ppo.mlp(opponent, obs), baseline), raw
        )
        learn = valid & ~opp
    else:
        learn = valid
    goal, time = aim(task, p, s, raw, flip, height)
    s = s._replace(
        goal=j.where(valid[:, None], goal, s.goal),
        remaining=j.where(valid[:, None], time, s.remaining),
        pending=j.zeros_like(valid),
    )
    return s, (obs, center, raw, mean, learn)


def act(task, p, low, s, k, bias, opening=None):
    idx = s.count % 2
    x = at(s.x, idx)
    obs, tilt, mag = pi.guide(p, x, s.goal, s.remaining)

    def residual(_):
        base = ppo.mlp(low, obs)
        if opening is not None:
            return j.where((s.count == 0)[:, None], ppo.mlp(opening[1], obs), base)
        return base

    bias = jax.lax.cond(k == 0, residual, lambda _: bias, None)
    u = pi.command(tilt, mag, bias)
    wait = s.goal[:, :3] - 0.19 * s.goal[:, 3:6] * j.clip(s.goal[:, 6:], 0.0, 3.0)
    active = (s.remaining > -0.035) & ~s.pending[:, None]
    if task == "attack":
        active &= (s.count < 2)[:, None]
    select = active & (j.arange(2) == idx[:, None])
    goals = j.where(select[..., None], wait[:, None], rules.ANCHORS[task])
    holding = pi.approach(s.x, goals)
    use = select & (s.remaining <= pi.WINDOW * cf.DT + 0.0001)
    return j.where(use[..., None], u[:, None], holding), bias


def evolve(task, p, w, s, u, i):
    domain = w.domain.at[..., 2:].multiply(j.where((i // 200) % 2 == 0, 1.0, -1.0))
    x = cf.advance(p, domain, s.x, u)
    b = s.ball + cf.DT * s.velocity + 0.5 * pi.G * cf.DT**2
    v = s.velocity + cf.DT * pi.G
    x, b, v, hit, body = collide(p, s.x, s.ball, x, b, v, s.cooldown, w.domain, w.restitution)
    score = rules.score(task, x[..., :3], b, v, s.ball, hit, body, s.count, s.gap)
    contact = s.alive & score.hit
    finish = s.alive & score.done
    active = s.alive & ~finish
    turn = s.count + contact.astype(j.int32)
    switch = contact & active
    if task == "attack":
        switch &= turn < 2
    spike = (s.count == 1) & contact
    error = rules.length(b[:, :2] - rules.TARGET)
    out = State(
        x,
        b,
        v,
        turn,
        j.where(j.abs(b[:, 1]) <= 0.1, 1, s.gap + 1),
        j.where(hit, 6, j.maximum(s.cooldown - 1, 0)),
        s.pending | switch,
        s.goal,
        s.remaining - cf.DT,
        active,
        s.duration + s.alive.astype(j.int32),
        j.where(finish, score.result, s.outcome),
        j.where(finish, score.code, s.code),
        s.crosses + (score.cross & s.alive).astype(j.int32),
        s.highs + (score.high & s.alive).astype(j.int32),
        s.target | (score.in_target & s.alive),
        s.downward | (score.downward & s.alive),
        j.where(finish, error, s.error),
        j.where(spike, v[:, 2], s.spike),
        s.pay + j.where(s.alive[:, None], score.reward, 0.0),
    )
    event = j.stack(
        (
            j.where(contact, s.count % 2, -1),
            score.cross,
            score.high,
            score.in_target,
            score.downward,
            score.code,
            score.result,
        ),
        -1,
    )
    return out, (x[..., :7], b, v, event)


def compress(history):
    """Sum each player's rewards between its actual legal decisions."""
    obs, states, pre, means, learn, r = history
    frames = learn.shape[0]
    indices = jax.vmap(
        lambda a: j.nonzero(a, size=MAX_DECISIONS, fill_value=frames)[0], in_axes=1, out_axes=1
    )(learn)

    def gather(x):
        return x[indices.clip(max=frames - 1), j.arange(learn.shape[1])]

    cumulative = j.concatenate((j.zeros_like(r[:1]), j.cumsum(r, 0)), 0)
    edges = j.concatenate((indices, j.full_like(indices[:1], frames)), 0)
    reward = j.diff(cumulative[edges, j.arange(learn.shape[1])], axis=0)
    return ppo.Batch(
        gather(obs), gather(states), gather(pre), gather(means), indices < frames, reward
    )


def play(
    task,
    p,
    low,
    actor,
    opponent,
    key,
    n,
    level,
    sigma,
    mode,
    frames,
    *,
    record=False,
    train=True,
    opening=None,
):
    if opening is not None and task != "juggle":
        raise ValueError("Opening policy is only defined for cooperative juggling")
    a, b, c = jax.random.split(key, 3)
    s, w = reset(task, p, a, n, level, mode)
    noise = jax.random.normal(b, (MAX_DECISIONS, n, 4)) * sigma
    fixed = jax.random.uniform(c, (MAX_DECISIONS, n, 4), minval=-1.0, maxval=1.0) * j.array(
        [0.5, 0.67, 0.38, 0.3]
    )

    def step(s, i):
        lookup = (j.minimum(s.count, MAX_DECISIONS - 1), j.arange(n))
        before = s.pay
        s, info = decide(task, p, w, s, actor, opponent, noise[lookup], fixed[lookup], opening)

        def control(carry, k):
            state, bias = carry
            u, bias = act(task, p, low, state, k, bias, opening)
            state, trace = evolve(task, p, w, state, u, i * pi.HOLD + k)
            return (state, bias), trace if record else None

        (s, _), trace = jax.lax.scan(control, (s, j.zeros((n, 3))), j.arange(pi.HOLD))
        reward = at(s.pay - before, w.learner)
        return s, ((*info, reward) if train else None, trace)

    s, (events, trace) = jax.lax.scan(step, s, j.arange(frames // pi.HOLD))
    if record:
        trace = jax.tree.map(lambda x: x.reshape((-1, *x.shape[2:])), trace)
    batch = compress(events) if train else None
    return s, w, batch, trace


def metrics(task, s, w):
    common = dict(
        reward=at(s.pay, w.learner),
        hits=s.count.astype(j.float32),
        played=s.duration * cf.DT,
        crosses=s.crosses.astype(j.float32),
    )
    if task == "duel":
        result = s.outcome * (1 - 2 * w.learner)
        return dict(
            **common,
            win=(result > 0).astype(float),
            loss=(result < 0).astype(float),
            net=result.astype(float),
        )
    if task == "juggle":
        return dict(
            **common,
            high=s.highs.astype(float),
            survive=s.alive.astype(float),
            miss=(s.crosses - s.highs).astype(float),
        )
    return dict(
        **common,
        pair=(s.count == 2).astype(float),
        target=s.target.astype(float),
        down=s.downward.astype(float),
        error=s.error,
    )
