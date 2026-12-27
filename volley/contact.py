"""Two-way ball and racket impulses with swept moving plane intersections."""

import jax.numpy as j

from . import plant as cf
from . import policy as pi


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
    hit = candidate & (j.arange(2) == hitter[:, None])
    body = (pi.norm(d1)[..., 0] < pi.RADIUS + 0.028) & free & ~hit
    mass = p["mass"] * domain[..., :1]
    dv = (1 + restitution[:, None]) * closing * n / (1 + pi.BALL_MASS / mass)
    dv = j.where(hit[..., None], dv, 0.0)
    recoil = -dv * pi.BALL_MASS / mass
    x = x.at[..., 7:10].add(recoil).at[..., :3].add(recoil * after)
    return x, b + (dv * after).sum(1), v + dv.sum(1), hit, body
