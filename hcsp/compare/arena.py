"""Three touch-triggered decisions. Shared observations, aim bounds, and team scores."""

from typing import NamedTuple

import jax
import jax.numpy as j

from .. import game, policy

HORIZON = 560
AIM = j.array([[2.0, -2.0, 2.2], [2.0, 1.5, 2.8], [-5.0, 0.0, 0.2]])
RANGE = j.array([[0.75, 1.3], [0.75, 1.3], [0.50, 2.55]])
HEIGHT = j.array([1.7, 2.2, 2.8])
TIMES = j.array([1.30, 1.35, 1.04])
OBS = 18


class Start(NamedTuple):
    drones: jax.Array  # position + velocity for six aircraft
    ball: jax.Array  # position + velocity after last contact


class Segment(NamedTuple):
    source: Start
    next: Start
    stage: jax.Array
    pre_tanh: jax.Array
    valid: jax.Array
    touched: jax.Array


class Context(NamedTuple):
    anchors: jax.Array
    domain: jax.Array
    rest: jax.Array


def cat(*a):
    return j.concatenate(a, axis=-1)


def at(x, i):
    return x[j.arange(len(i)), i]


def predict_contact(ball, height):
    """Gravity only between two consecutive touches."""
    b, v = ball[:, :3], ball[:, 3:]
    time = (v[:, 2:] + j.sqrt(j.maximum(0.01, v[:, 2:] ** 2 + 19.62 * (b[:, 2:] - height)))) / 9.81
    time = j.clip(time, 0.08, 2.2)
    return b + v * time + 0.5 * policy.G * time**2, v + policy.G * time, time


def observe(state, stage):
    """One local observation for the active role. Opponent strategy and wind are private."""
    self_state = at(state.drones, stage)
    recipient = at(state.drones, stage + 1)
    projected, incoming, time = predict_contact(state.ball, HEIGHT[stage, None])
    return cat(
        jax.nn.one_hot(stage, 3),
        (self_state[:, :3] - game.HOME[stage]),
        (recipient[:, :3] - game.HOME[stage + 1]),
        self_state[:, 3:6] / 3,
        (projected[:, :2] - self_state[:, :2]) / 2.0,
        incoming / 8.0,
        time - 1.0,
    )


def central(state, stage):
    return cat(
        observe(state, stage), state.drones.reshape((len(stage), -1)) / 4.0, state.ball / 6.0
    )


def aim(stage, raw):
    return AIM[stage].at[:, :2].add(RANGE[stage] * j.tanh(raw))


def reward(next_state, stage):
    """Shared contact score: pass close to a moving receiver, finish away from the defender."""
    landing, _, _ = predict_contact(next_state.ball, AIM[stage, 2:3])
    other = at(next_state.drones, stage + 1)
    d2 = ((landing[:, :2] - other[:, :2]) ** 2).sum(-1)
    pass_quality = j.exp(-0.8 * d2)
    at_receive, _, _ = predict_contact(next_state.ball, 1.7)
    separation = j.sqrt(0.001 + ((at_receive[:, :2] - other[:, :2]) ** 2).sum(-1))
    margin = j.minimum(3 - j.abs(landing[:, 1]), 6 - j.abs(landing[:, 0]))
    attack = jax.nn.sigmoid((separation - 1.9) * 4.0) * jax.nn.sigmoid(10 * margin)
    return j.where(stage == 2, 2.5 * attack, pass_quality)


def score(segments):
    return jax.vmap(reward)(segments.next, segments.stage) * segments.touched


def station_set(key, n, spread, interpolate=False):
    jitter = jax.random.uniform(key, (n, 6), minval=-1.0, maxval=1.0)
    anchors = j.broadcast_to(game.HOME, (n, 6, 3))
    anchors = anchors.at[:, 1:3, :2].add(
        jitter[:, :4].reshape(n, 2, 2) * j.array([0.42, 0.9]) * spread
    )
    reserve = j.where(j.abs(jitter[:, 4]) > 0.20, j.sign(jitter[:, 4]) * 1.5, 0.0)
    reserve = j.where(interpolate, jitter[:, 4] * 1.5, reserve)
    anchors = anchors.at[:, 3, 1].set(reserve)
    opponent = j.where(jitter[:, 5] > 0.0, 4, 1)
    return anchors, j.stack([j.ones_like(opponent), opponent], -1)


def summarize(frames):
    """Keep just the serve → pass → set → attack macro transitions before any fault."""
    drones, ball, event, action = frames
    n = ball.shape[1]
    active = j.cumsum(event[:, :, 5] != 0, axis=0) == 0
    touch = active & (event[:, :, 0] >= 0)
    order = j.cumsum(touch, axis=0)

    def extract(k):
        mask = touch & (order == k + 1) & (event[:, :, 0] == j.where(k == 0, 3, k - 1))
        ii, jj = j.argmax(mask, axis=0), j.arange(n)
        return Start(drones[ii, jj], ball[ii, jj]), action[ii, jj], mask.any(0)

    state, raw, valid = jax.vmap(extract)(j.arange(4))
    valid = j.cumprod(valid.astype(j.int32), axis=0).astype(bool)
    return Segment(
        jax.tree.map(lambda x: x[:-1], state),
        jax.tree.map(lambda x: x[1:], state),
        j.broadcast_to(j.arange(3)[:, None], (3, n)),
        raw[:-1],
        valid[:-1],
        valid[1:],
    )


def simulate(
    p,
    low,
    actor,
    key,
    eps,
    *,
    noise=game.CASES["duel"],
    spread=1.0,
    full=False,
    interpolate=False,
    remat=False,
    trace=False,
):
    """Physical matches in the original JAX game; one network decision after each first touch."""
    n = eps.shape[1]
    k1, k2 = jax.random.split(key)
    rally, domain, rest = game.reset(p, k1, n, noise, far_serves=True)
    anchors, tactics = station_set(k2, n, spread, interpolate)

    def one_step(state, i):
        out, (_, b, v, events) = game.step(
            p, low, domain, rest, noise[3], tactics, state, i, stations=anchors
        )
        role = j.minimum(out.player, 2)
        x = out.x
        d = cat(x[..., :3], x[..., 7:10])
        ball = cat(b, v)
        raw = at(eps.transpose(1, 0, 2), role)
        if actor is not None:
            raw += policy.mlp(actor, observe(Start(d, ball), role))
        target = aim(role, raw)
        pos, incoming, _ = predict_contact(ball, HEIGHT[role, None])
        goal = policy.impact(p, pos, incoming, target, TIMES[role, None])
        choose = (events[:, 0] >= 0) & (out.player < 3)
        out = out._replace(goal=j.where(choose[:, None], goal, out.goal))
        return out, ((d, ball, events, raw), x[..., :7] if full else None)

    if remat:
        one_step = jax.checkpoint(one_step)
    _, (frames, poses) = jax.lax.scan(one_step, rally, j.arange(game.LIMIT if full else HORIZON))
    transition = summarize(frames)
    if trace:
        return transition, frames[2]
    if full:
        return transition, (poses, frames[1][..., :3], frames[1][..., 3:], frames[2])
    return transition, Context(anchors, domain, rest)
