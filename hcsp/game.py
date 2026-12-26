"""Continuous 3v3 volleyball episodes. A shot plan never writes the ball state."""

from typing import NamedTuple

import jax
import jax.numpy as j

from . import plant as cf
from . import policy as pi
from . import rules

LIMIT = 1500
HOME = j.array(
    [
        [4.0, 0.0, 1.2],
        [2.0, -2.0, 1.8],
        [2.0, 1.5, 2.4],
        [-4.0, 0.0, 1.2],
        [-2.0, 2.0, 1.8],
        [-2.0, -1.5, 2.4],
    ]
)
TEAM = j.arange(6) >= 3
CASES = {
    # mass, rotor response, wind acceleration, time to corner, restitution spread
    "central": (0.0, 0.0, 0.0, 0.0, 0.0),
    "diagonal": (0.02, 0.05, 0.12, 1.38, 0.0),
    "duel": (0.025, 0.06, 0.16, 1.04, 0.01),
    "gust": (0.065, 0.14, 0.6, 1.38, 0.05),
}


class Rally(NamedTuple):
    x: jax.Array
    b: jax.Array
    v: jax.Array
    serving: jax.Array
    side: jax.Array
    last: jax.Array
    used: jax.Array
    cooldown: jax.Array
    player: jax.Array
    goal: jax.Array
    remaining: jax.Array


def reflect(far):
    sign = j.where(far, -1.0, 1.0)
    return j.stack((sign, sign, j.ones_like(sign)), -1)


def reset(p, key, n, noise, *, far_serves=False):
    """Uniform ranges from Coselfplay_Phase_two.yaml (sorted reversed y bounds)."""
    a, d, f, g = jax.random.split(key, 4)
    rand = jax.random.uniform(a, (n, 6, 12), minval=-0.1, maxval=0.1)
    serving = jax.random.bernoulli(f, shape=(n,))
    if far_serves:
        serving = j.ones_like(serving)
    spread = j.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    canonical = j.array([[4.0, 0.0, 1.0], [2.0, -2.0, 1.8], [2.0, 1.5, 2.5]])
    player = serving.astype(j.int32) * 3
    first = player[:, None] == j.arange(6)
    serve_pos = j.array([6.0, 0.0, 1.9]) + rand[..., :3] * j.array([0.0, 0.0, 1.0])
    pos = j.where(
        first[..., None],
        serve_pos,
        j.tile(canonical, (2, 1)) + rand[..., :3] * j.tile(spread, (2, 1)),
    ) * reflect(TEAM)
    rpy = rand[..., 3:6] + TEAM[:, None] * j.array([0.0, 0.0, j.pi])
    x = cf.initialize(p, pos, rpy, rand[..., 6:9], rand[..., 9:12])
    b = (
        j.array([6.0, 0.0, 4.9])
        + jax.random.uniform(d, (n, 3), minval=-0.1, maxval=0.1) * j.array([0.0, 1.0, 1.0])
    ) * reflect(serving)
    m, r, wind, _, rest = noise
    jitter = jax.random.uniform(g, (n, 6, 6), minval=-1.0, maxval=1.0)
    domain = j.array([1.0, 1.0, 0.0, 0.0, 0.0]) + jitter[..., :5] * j.array(
        [m, r, wind, wind, 0.6 * wind]
    )
    restitution = pi.RESTITUTION + jitter[:, 0, 5:6] * rest
    t = j.full((n, 1), pi.WINDOW * cf.DT)
    dest = j.array([-3.9, 0.0, 1.7]) * reflect(serving)
    goal = pi.impact(p, b + 0.5 * pi.G * t**2, pi.G * t, dest, 1.5)
    used = (TEAM == serving[:, None]) & ~first
    rally = Rally(
        x,
        b,
        j.zeros_like(b),
        j.ones_like(serving),
        serving,
        serving,
        used,
        j.zeros((n, 6), j.int32),
        player,
        goal,
        t,
    )
    return rally, domain, restitution


def next_plan(p, b, v, hitter, serve, flight, tactics):
    """Choose one-pass, set or attack based on actual contact, then predict interception."""
    cross = serve | ((hitter % 3) == 2)
    far = (hitter >= 3) ^ cross
    role = j.where(cross, 0, (hitter + 1) % 3)
    actor = role + 3 * far.astype(j.int32)
    z = j.array([1.7, 2.2, 2.8])[role, None]
    vz = v[:, 2:]
    disc = vz**2 + 19.62 * (b[:, 2:] - z)
    t = j.clip((vz + j.sqrt(j.maximum(disc, 0.01))) / 9.81, 0.08, 2.2)
    future = b + t * v + 0.5 * pi.G * t**2
    incoming = v + pi.G * t
    target = j.array([[2.0, -2.0, 2.2], [2.0, 1.5, 2.8], [-3.9, 0.0, 1.7]])[role]
    # Attack.yaml anchors at z=.2. The defending team can move in advance,
    # but learns the actual incoming trajectory only after the ball leaves the disk.
    attack = (role[:, None] == 2) & (flight > 0)
    tactic = tactics[j.arange(b.shape[0]), far.astype(j.int32)]
    lane = j.where(tactic >= 3, 2.0, -2.0)
    corner = j.broadcast_to(j.array([-5.0, 0.0, 0.2]), b.shape).at[:, 1].set(lane)
    target = j.where(attack, corner, target) * reflect(far)
    duration = j.where(attack, flight, j.array([1.3, 1.35, 1.3])[role, None])
    return actor, pi.impact(p, future, incoming, target, duration), t


def collide(p, before, origin, x, b, v, cooldown, domain, restitution):
    """Find the first disk crossed in this 10 ms interval and apply equal and opposite impulses.

    A constrained massless racket transmits normal impulse through the CoM.
    Interpolate the signed distance to the moving disk to avoid timestep tunneling.
    """
    n0, n1 = cf.axes(before)[..., 2], cf.axes(x)[..., 2]
    d0, d1 = origin[:, None] - before[..., :3], b[:, None] - x[..., :3]
    h0, h1 = pi.dot(d0, n0), pi.dot(d1, n1)
    t = j.clip((h0 - pi.OFFSET) / j.maximum(h0 - h1, 1e-8), 0.0, 1.0)
    n = pi.unit(n0 + t * (n1 - n0))
    rel = d0 + t * (d1 - d0)
    radius = pi.norm(rel - pi.dot(n, rel) * n)
    after = (1 - t) * cf.DT
    contact_v = before[..., 7:10] + t * (x[..., 7:10] - before[..., 7:10])
    closing = pi.dot(contact_v - (v[:, None] - pi.G * after), n)
    free = cooldown == 0
    candidate = ((h0 >= pi.OFFSET) & (h1 < pi.OFFSET) & (radius <= pi.RACKET) & (closing > 0.02))[
        ..., 0
    ] & free
    hitter = j.argmin(j.where(candidate, t[..., 0], j.inf), axis=-1)
    hit = candidate & (j.arange(6) == hitter[:, None])
    body = (pi.norm(d1)[..., 0] < pi.RADIUS + 0.028) & free & ~hit
    mass = p["mass"] * domain[..., :1]
    dv = (1 + restitution[:, None]) * closing * n / (1 + pi.BALL_MASS / mass)
    dv = j.where(hit[..., None], dv, 0.0)
    recoil = -dv * pi.BALL_MASS / mass
    x = x.at[..., 7:10].add(recoil).at[..., :3].add(recoil * after)
    return x, b + (dv * after).sum(1), v + dv.sum(1), hit, body


def step(p, params, domain, restitution, flight, tactics, rally, i, *, stations=None):
    x, b, v, serving, side, last, used, cooldown, player, goal, remaining = rally
    rows = j.arange(x.shape[0])
    # Approach from below to give the vehicle room to accelerate before contact.
    wait = goal[:, :3] - 0.19 * goal[:, 3:6] * j.clip(goal[:, 6:], 0.0, 3.0)
    mask = (j.arange(6) == player[:, None]) & (remaining > -0.04)
    homes = j.broadcast_to(HOME, x[..., :3].shape)
    reserve = (tactics % 3 - 1) * 1.5 * j.array([1.0, -1.0])
    reserve = j.where((flight > 0) & ~serving[:, None], reserve, 0.0)
    homes = homes.at[:, ::3, 1].set(reserve)
    if stations is not None:
        homes = stations
    u = pi.approach(x, j.where(mask[..., None], wait[:, None], homes))
    strike = pi.act(p, params, x[rows, player], goal, remaining)
    use = (remaining <= pi.WINDOW * cf.DT + 0.0001) & (remaining > -0.04)
    u = u.at[rows, player].set(j.where(use, strike, u[rows, player]))
    # A wind reversal every two seconds in the stress suite.
    factor = j.where((i // 200) % 2 == 0, 1.0, -1.0)
    actual = domain.at[..., 2:].multiply(factor)
    x = cf.advance(p, actual, x, u)
    b = b + cf.DT * v + 0.5 * cf.DT**2 * pi.G
    v = v + cf.DT * pi.G
    x, b, v, hit, off = collide(p, rally.x, rally.b, x, b, v, cooldown, domain, restitution)
    cooldown = j.where(hit, 3, j.maximum(cooldown - 1, 0))
    crossing = side != (b[:, 0] < 0.0)
    used &= ~(crossing[:, None] & (TEAM == side[:, None]))
    side ^= crossing
    wrong = hit & used
    used |= hit
    scored = hit.any(-1)
    hitter = j.argmax(hit, -1)
    last = j.where(scored, hitter >= 3, last)
    near, far, both = rules.winner(x[..., :3], off, wrong, b, last)
    fault = (off | wrong).any(-1)
    code = j.select(
        [fault, rules.net(b), b[:, 2] < 0.3, near | far | both], [1, 2, 3, 4], default=0
    )
    events = j.stack((j.where(scored, hitter, -1), crossing, near, far, both, code), -1)
    actor, aim, time = next_plan(p, b, v, hitter, serving, flight, tactics)
    player = j.where(scored, actor, player)
    goal = j.where(scored[:, None], aim, goal)
    remaining = j.where(scored[:, None], time, remaining - cf.DT)
    out = Rally(x, b, v, serving & ~scored, side, last, used, cooldown, player, goal, remaining)
    return out, (x[..., :7], b, v, events)


def play(p, params, key, n, noise, tactics=None, horizon=LIMIT):
    if tactics is None:
        tactics = jax.random.randint(jax.random.fold_in(key, 91), (n, 2), 0, 6)
    state, domain, restitution = reset(p, key, n, noise)
    _, frames = jax.lax.scan(
        lambda state, i: step(p, params, domain, restitution, noise[3], tactics, state, i),
        state,
        j.arange(horizon),
    )
    return state, frames
