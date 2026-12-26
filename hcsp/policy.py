"""Shared interception policy with a differentiable terminal impact objective."""

import jax
import jax.numpy as j

from . import plant

BALL_MASS = 0.005
RADIUS = 0.1
RACKET = 0.2
OFFSET = 0.05 + RADIUS
RESTITUTION = 0.8
G = j.array([0.0, 0.0, -9.81])
WINDOW = 62


def dot(a, b):
    return j.sum(a * b, axis=-1, keepdims=True)


def norm(a):
    return j.sqrt(dot(a, a) + 1e-9)


def unit(a):
    return a / norm(a)


def impact(p, ball, incoming, target, flight_time):
    """Invert the frictionless two-body impact law to get p*, n*, v*·n*."""
    desired = (target - ball) / flight_time - 0.5 * G * flight_time
    dv = desired - incoming
    n = unit(dv)
    vn = dot(incoming, n) + norm(dv) * (1 + BALL_MASS / p["mass"]) / (1 + RESTITUTION)
    return j.concatenate((ball - OFFSET * n, n, vn), -1)


def init(key):
    sizes = [22, 64, 64, 3]
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        w = jax.random.normal(jax.random.fold_in(key, i), (a, b)) * (
            1 / a**0.5 if b != 3 else 0.001
        )
        layers.append((w, j.zeros(b)))
    return layers


def mlp(params, obs):
    for w, b in params[:-1]:
        obs = j.tanh(obs @ w + b)
    w, b = params[-1]
    return obs @ w + b


def approach(x, pos):
    """Return to the role's waiting position or approach a distant incoming ball."""
    v = x[..., 7:10]
    acc = 13 * (pos - x[..., :3]) - 5.8 * v - G
    acc = j.clip(acc, j.array([-7.0, -7.0, 5.0]), j.array([7.0, 7.0, 16.0]))
    return j.concatenate((unit(acc), norm(acc)), -1)


def act(p, params, x, goal, time):
    """Analytical position guide plus a learned body tilt / collective residual."""
    dp = goal[..., :3] - x[..., :3]
    direction, speed = goal[..., 3:6], goal[..., 6:]
    v, w = x[..., 7:10], x[..., 10:13]
    r = plant.axes(x)
    n = r[..., 2]
    dn = r[..., 0] * w[..., 1:2] - r[..., 1] * w[..., :1]
    collective = plant.motor_forces(p, x).sum(-1, keepdims=True) / p["mass"]
    t = j.maximum(time, 0.23)
    # Cubic on the normal; free terminal tangent velocity.
    free = 2.6 * (dp / t - v) / t
    normal = (6 * dot(dp, direction) / t - 4 * dot(v, direction) - 2 * speed) / t
    guide = free + direction * (normal - dot(direction, free)) + 0.53 * v - G
    guide = j.clip(guide, j.array([-8.0, -8.0, 4.0]), j.array([8.0, 8.0, 18.0]))
    blend = j.clip((time - 0.15) / 0.18, 0.0, 1.0)
    tilt = blend * unit(guide) + (1 - blend) * direction
    obs = j.concatenate(
        (
            dp,
            v / 2,
            n - direction,
            dn / 6,
            direction,
            speed / 3,
            (collective - 10) / 6,
            time * 3 - 1,
            guide / 10,
            blend,
        ),
        -1,
    )
    u = mlp(params, obs)
    tilt = tilt.at[..., :2].add(0.45 * u[..., :2])
    force = norm(guide) + 6 * u[..., 2:]
    return j.concatenate((unit(tilt), j.clip(force, 2.1, 18.4)), -1)
